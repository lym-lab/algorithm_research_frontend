"""Close the reversible audio chain with a fixed, model-independent diagnostic signal."""

from hashlib import sha256
import os
from struct import Struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff, unique_chunk
from audio_privacy import MAX_WAV, decode_wav, derive_key
from perturbation_message import BLOCK_SIZE, COEFFICIENT_BITS, HEADER, decode_message, encode_message
from reversible_pcm import CapacityError, embed_expanded, extract_expanded


MAGIC = b"ISF1"
OVERFLOW_CHUNK = b"ISOF"
PACKET_LENGTH = Struct("<I")
SALT_BYTES, NONCE_BYTES, TAG_BYTES, HASH_BYTES = 16, 12, 16, 32
ENVELOPE_HEADER_BYTES = len(MAGIC) + SALT_BYTES + NONCE_BYTES


def payload_size(coefficient_count, decay):
    coefficient_bytes = (coefficient_count * COEFFICIENT_BITS + 7) // 8
    remainder_bytes = (coefficient_count * BLOCK_SIZE * (decay - 1).bit_length() + 7) // 8
    return (ENVELOPE_HEADER_BYTES + TAG_BYTES + PACKET_LENGTH.size + HEADER.size
            + coefficient_bytes + remainder_bytes + HASH_BYTES)


def _layout(wav):
    if len(wav) > MAX_WAV:
        raise ValueError("Expected a WAV within the fixture size limit")
    audio = decode_wav(wav)
    chunk = unique_chunk(wav, b"data")
    if audio.channels != 1 or chunk is None or chunk[3] - chunk[2] != len(audio.pcm):
        raise ValueError("Expected a single complete mono PCM data chunk")
    return np.frombuffer(audio.pcm, dtype="<i2").astype(np.int32), chunk[2], chunk[3]


def _write(wav, pcm, start, end):
    if np.any(pcm < -32768) or np.any(pcm > 32767):
        raise ValueError("Fixed signal would clip a PCM sample")
    return wav[:start] + pcm.astype("<i2").tobytes() + wav[end:]


def _remainder_bits(values, width):
    shifts = np.arange(width - 1, -1, -1)
    return np.packbits((values[:, None] >> shifts) & 1).tobytes()


def _recover_remainders(packed, count, decay):
    width = (decay - 1).bit_length()
    required = count * width
    if len(packed) != (required + 7) // 8:
        raise ValueError("Wrong number of rounding residues")
    if not width:
        return np.zeros(count, dtype=np.int32)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    if bits[required:].any():
        raise ValueError("Invalid rounding residue padding")
    weights = 1 << np.arange(width - 1, -1, -1)
    remainder = bits[:required].reshape(-1, width) @ weights
    if np.any(remainder >= decay):
        raise ValueError("Rounding residue outside the valid range")
    return remainder


def seal_fixture(original, first, coefficient_count, decay, password, max_change=128, allow_overflow=False):
    """Insert fixed zero-sum pulses, then store a sealed description in the WAV samples."""
    pcm, start, end = _layout(original)
    if unique_chunk(original, OVERFLOW_CHUNK) is not None:
        raise ValueError("Diagnostic overflow chunk already exists")
    count = coefficient_count * BLOCK_SIZE
    if not 0 <= first < first + count <= pcm.size or not 1 <= decay <= 16:
        raise ValueError("Invalid test window or attenuation factor")
    if coefficient_count % 2:
        raise ValueError("The diagnostic sequence uses complete positive/negative pulse pairs")
    pulse = 1 + np.arange(coefficient_count // 2, dtype=np.int32) % 15
    coefficients = np.column_stack((pulse, -pulse)).flatten()
    units = np.repeat(coefficients, BLOCK_SIZE)
    message = encode_message(units, first, 1, decay)
    quotient, remainder = np.divmod(pcm[first:first + count], decay)
    pcm[first:first + count] = quotient + np.cumsum(units, dtype=np.int32)
    modified = _write(original, pcm, start, end)
    salt, nonce = os.urandom(SALT_BYTES), os.urandom(NONCE_BYTES)
    header = MAGIC + salt + nonce
    plaintext = (PACKET_LENGTH.pack(len(message)) + message + _remainder_bits(remainder, (decay - 1).bit_length())
                 + sha256(original).digest())
    payload = header + AESGCM(derive_key(password, salt)).encrypt(nonce, plaintext, header + sha256(modified).digest())
    assert len(payload) == payload_size(coefficient_count, decay)
    try:
        return embed_expanded(modified, payload, max_change=max_change)
    except CapacityError as exc:
        if not allow_overflow:
            raise
        extra = CHUNK_HEADER.pack(OVERFLOW_CHUNK, len(payload)) + payload + bytes(len(payload) & 1)
        return as_riff(modified[8:] + extra), exc.capacity_bytes


def _unwrap(carrier):
    chunk = unique_chunk(carrier, OVERFLOW_CHUNK)
    if chunk is None:
        return extract_expanded(carrier)
    _, offset, begin, end, next_offset = chunk
    if next_offset != len(carrier) or next_offset != end and carrier[end] != 0:
        raise ValueError("Invalid diagnostic overflow chunk layout")
    return as_riff(carrier[8:offset]), carrier[begin:end]


def unseal_fixture(carrier, password):
    modified, payload = _unwrap(carrier)
    if not payload.startswith(MAGIC) or len(payload) < ENVELOPE_HEADER_BYTES + TAG_BYTES:
        raise ValueError("Invalid diagnostic recovery envelope")
    header = payload[:ENVELOPE_HEADER_BYTES]
    salt, nonce = header[len(MAGIC):-NONCE_BYTES], header[-NONCE_BYTES:]
    try:
        value = AESGCM(derive_key(password, salt)).decrypt(nonce, payload[ENVELOPE_HEADER_BYTES:],
                                                         header + sha256(modified).digest())
    except InvalidTag as exc:
        raise ValueError("Diagnostic recovery authentication failed") from exc
    if len(value) < PACKET_LENGTH.size + HEADER.size + HASH_BYTES:
        raise ValueError("Incomplete diagnostic recovery envelope")
    message_end = PACKET_LENGTH.size + PACKET_LENGTH.unpack_from(value)[0]
    if message_end > len(value) - HASH_BYTES:
        raise ValueError("Invalid diagnostic message length")
    units, first, epsilon, scale = decode_message(value[PACKET_LENGTH.size:message_end])
    pcm, start, end = _layout(modified)
    if epsilon != 1 or scale != int(scale) or not 1 <= scale <= 16 or not 0 <= first < first + units.size <= pcm.size:
        raise ValueError("Invalid test window or PCM scale")
    decay = int(scale)
    remainder = _recover_remainders(value[message_end:-HASH_BYTES], units.size, decay)
    section = slice(first, first + units.size)
    pcm[section] = (pcm[section] - np.cumsum(units, dtype=np.int32)) * decay + remainder
    original = _write(modified, pcm, start, end)
    if sha256(original).digest() != value[-HASH_BYTES:]:
        raise ValueError("Recovered WAV digest mismatch")
    return original
