"""Reversible storage in complete blocks of digital silence for synthetic speech."""

from struct import Struct
import numpy as np

from audio_privacy import decode_wav, encode_wav
from reversible_pcm import CapacityError


BLOCK = 128
HEADER = Struct("<4sBI")
MAGIC = b"SLB1"


def _layout(wav):
    audio = decode_wav(wav)
    if audio.channels != 1 or encode_wav(audio, audio.pcm) != wav:
        raise ValueError("Expected canonical mono WAV")
    pcm = np.frombuffer(audio.pcm, dtype="<i2").copy()
    size = len(pcm) // BLOCK
    header_samples = HEADER.size * 8 + size
    if size < 2:
        raise CapacityError(0)
    return audio, pcm, pcm[:size * BLOCK].reshape(size, BLOCK), header_samples


def embed_alias(public, packet):
    audio, pcm, blocks, count = _layout(public)
    silent = np.all(blocks == 0, axis=1)
    silent[:(count + BLOCK - 1) // BLOCK] = False
    slots = int(silent.sum()) * BLOCK
    capacity = max(0, (slots * 6 - count) // 8)
    if not packet.startswith(b"ALS1") or len(packet) > capacity:
        raise CapacityError(capacity)
    bits = np.concatenate(((pcm[:count] & 1).astype(np.uint8), np.unpackbits(np.frombuffer(packet, dtype=np.uint8))))
    width = (bits.size + slots - 1) // slots
    bits = np.pad(bits, (0, -bits.size % width))
    symbols = bits.reshape(-1, width) @ (1 << np.arange(width - 1, -1, -1))
    # Center the code values around zero. Unused slots stay silent.
    data = np.zeros(slots, dtype="<i2")
    data[:len(symbols)] = symbols - (1 << (width - 1))
    blocks[silent] = data.reshape(-1, BLOCK)
    header = HEADER.pack(MAGIC, width, len(packet))
    flags = np.concatenate((np.unpackbits(np.frombuffer(header, dtype=np.uint8)), silent))
    pcm[:count] = (pcm[:count] & -2) | flags
    return encode_wav(audio, pcm.tobytes()), capacity


def extract_alias(carrier):
    audio, pcm, blocks, count = _layout(carrier)
    flags = (pcm[:count] & 1).astype(np.uint8)
    magic, width, length = HEADER.unpack(np.packbits(flags[:HEADER.size * 8]).tobytes())
    if magic != MAGIC:
        return None
    silent = flags[HEADER.size * 8:].astype(bool)
    if not 1 <= width <= 6 or not length or silent[:(count + BLOCK - 1) // BLOCK].any():
        raise ValueError("Invalid silence layout")
    samples = blocks[silent].flatten()
    needed = count + length * 8
    used = (needed + width - 1) // width
    if used > samples.size or samples[used:].any():
        raise ValueError("Invalid silence payload size")
    codes = samples[:used].astype(np.int32) + (1 << (width - 1))
    if np.any((codes < 0) | (codes >= 1 << width)):
        raise ValueError("Invalid silence samples")
    bits = ((codes[:, None] >> np.arange(width - 1, -1, -1)) & 1).flatten().astype(np.uint8)
    if bits[needed:].any():
        raise ValueError("Invalid silence padding")
    blocks[silent] = 0
    pcm[:count] = (pcm[:count] & -2) | bits[:count]
    return encode_wav(audio, pcm.tobytes()), np.packbits(bits[count:needed]).tobytes()
