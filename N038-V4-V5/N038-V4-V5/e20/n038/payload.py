"""Explicit MSB-first payload transport. This module does not implement BCC."""
from dataclasses import dataclass
from math import prod
import numpy as np

BIT_ORDER = "big"

def bytes_to_bits(payload):
    if not isinstance(payload,(bytes,bytearray,memoryview)):
        raise TypeError("Expected serialized bytes, including BCC ciphertext when implemented")
    return np.unpackbits(np.frombuffer(bytes(payload),dtype=np.uint8),bitorder=BIT_ORDER)

def checked_bits(bits):
    a=np.asarray(bits)
    if a.ndim!=1 or not np.all((a==0)|(a==1)):
        raise ValueError("Expected a one-dimensional binary sequence")
    return a.astype(np.uint8,copy=False)

def bits_to_bytes(bits):
    a=checked_bits(bits)
    if len(a)%8:
        raise ValueError("Byte decoding requires a multiple of 8 bits; remove explicit padding first")
    return np.packbits(a,bitorder=BIT_ORDER).tobytes()

@dataclass(frozen=True)
class BinaryImage:
    """Binary bitmap payload: shape is external metadata, not a secret label."""
    height: int
    width: int
    packed_bytes: bytes
    valid_bits: int

def encode_binary_image(image):
    a=np.asarray(image)
    if a.ndim!=2 or not a.size or not np.all((a==0)|(a==1)):
        raise ValueError("Expected a nonempty binary image; no implicit thresholding")
    packed=np.packbits(a.astype(np.uint8).reshape(-1),bitorder=BIT_ORDER).tobytes()
    return BinaryImage(a.shape[0],a.shape[1],packed,a.size)

def decode_binary_image(payload):
    if payload.height<=0 or payload.width<=0 or payload.valid_bits != payload.height*payload.width:
        raise ValueError("Invalid image shape/bit count")
    if len(payload.packed_bytes) != (payload.valid_bits+7)//8:
        raise ValueError("Image byte count mismatch")
    bits=bytes_to_bits(payload.packed_bytes)
    if np.any(bits[payload.valid_bits:]):
        raise ValueError("Nonzero image padding")
    return bits[:payload.valid_bits].reshape(payload.height,payload.width)

def capacity_report(ciphertext_bytes, bits_per_frame, available_frames):
    """Account for ciphertext expansion, not just plaintext pixel count."""
    for value in (ciphertext_bytes,bits_per_frame,available_frames):
        if not isinstance(value,int) or isinstance(value,bool):
            raise TypeError("Capacity counts must be integers")
    if ciphertext_bytes<0 or bits_per_frame<=0 or available_frames<0:
        raise ValueError("Invalid capacity parameters")
    bits=ciphertext_bytes*8
    needed=(bits+bits_per_frame-1)//bits_per_frame
    return {"ciphertext_bits":bits,"bits_per_frame":bits_per_frame,
            "available_frames":available_frames,"required_frames":needed,
            "fits":needed<=available_frames,
            "last_frame_padding_bits":needed*bits_per_frame-bits,
            "policy":"single serialized ciphertext; no silent truncation or repetition"}

