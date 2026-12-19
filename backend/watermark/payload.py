"""32-bit MSB-first copyright IDs and independently decoded watermark blocks."""

from dataclasses import dataclass
from numbers import Integral
import re

import numpy as np

from config import WatermarkConfig
from watermark_codec import generate_pn


def _check_config(config):
    if not isinstance(config, WatermarkConfig) or config.payload_bits != 32:
        raise ValueError("payload protocol requires WatermarkConfig with payload_bits=32")


def _binary_array(values, name, length=None):
    """Validate before casting so truncation cannot hide invalid input."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional binary array") from exc
    if array.ndim != 1 or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a one-dimensional binary array")
    if length is not None and array.size != length:
        raise ValueError(f"{name} must contain exactly {length} bits")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only 0 and 1")
    return array.astype(np.uint8, copy=True)


def payload_hex_to_bits(payload_hex, config):
    _check_config(config)
    if not isinstance(payload_hex, str) or re.fullmatch(r"[0-9a-fA-F]{8}", payload_hex) is None:
        raise ValueError("payload_hex must contain exactly 8 hexadecimal digits without a prefix")
    binary = format(int(payload_hex, 16), "032b")
    return np.array([int(bit) for bit in binary], dtype=np.uint8)


def bits_to_payload_hex(bits, config):
    _check_config(config)
    values = _binary_array(bits, "payload bits", 32)
    binary = "".join(str(int(bit)) for bit in values)
    return format(int(binary, 2), "08X")


def build_plaintext_block(payload_bits, config):
    _check_config(config)
    payload = _binary_array(payload_bits, "payload bits", config.payload_bits)
    sync = _binary_array([int(bit) for bit in config.sync_code], "sync code", 16)
    return _binary_array(np.concatenate((sync, sync, payload)), "plaintext block", config.block_length)


def encrypt_payload_block(plaintext_block, config):
    """Apply the paper's PN XOR operation; no cryptographic security claim."""
    _check_config(config)
    block = _binary_array(plaintext_block, "watermark block", config.block_length)
    pn = _binary_array(generate_pn(config.block_length, config.pn_seed), "PN", config.block_length)
    return np.bitwise_xor(block, pn)


def decrypt_payload_block(encrypted_block, config):
    """PN XOR is its own inverse; use the same validated block operation."""
    return encrypt_payload_block(encrypted_block, config)


def build_repeated_watermark(payload_hex, repeat_count, config):
    _check_config(config)
    if isinstance(repeat_count, bool) or not isinstance(repeat_count, Integral) or repeat_count <= 0:
        raise ValueError("repeat_count must be a positive integer; bool is not allowed")
    payload = payload_hex_to_bits(payload_hex, config)
    block = encrypt_payload_block(build_plaintext_block(payload, config), config)
    return np.tile(block, repeat_count)


@dataclass(frozen=True)
class PayloadBlockResult:
    sync_ok: bool
    payload_bits: tuple[int, ...] | None
    payload_hex: str | None
    reason: str | None


def decode_payload_block(encrypted_block, config):
    plaintext = decrypt_payload_block(encrypted_block, config)
    length = config.sync_length
    if not np.array_equal(plaintext[:length], plaintext[length:2 * length]):
        return PayloadBlockResult(False, None, None, "sync_mismatch")
    payload = plaintext[2 * length:]
    return PayloadBlockResult(
        True, tuple(int(bit) for bit in payload), bits_to_payload_hex(payload, config), None
    )


@dataclass(frozen=True)
class RepeatedWatermarkResult:
    blocks: tuple[PayloadBlockResult, ...]
    total_blocks: int
    valid_blocks: int
    invalid_blocks: int
    trailing_bits: int
    sync_success_rate: float | None


def decode_repeated_watermark(received_bits, config):
    """Decode complete blocks in order, retaining distinct IDs and failures."""
    _check_config(config)
    received = _binary_array(received_bits, "received bits")
    total, trailing = divmod(received.size, config.block_length)
    blocks = tuple(
        decode_payload_block(received[i * config.block_length:(i + 1) * config.block_length], config)
        for i in range(total)
    )
    valid = sum(block.sync_ok for block in blocks)
    rate = valid / total if total else None
    return RepeatedWatermarkResult(blocks, total, valid, total - valid, trailing, rate)
