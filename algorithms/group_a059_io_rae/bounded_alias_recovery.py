"""Fixed-size storage for audible substitutions with bounded PCM error outside the replaced span."""

from hashlib import sha256
import lzma
import os
from struct import Struct
import zlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from audio_privacy import MAX_WAV, decode_wav, derive_key, encode_wav
from spoken_alias import _pcm16, _spoken_samples


MAGIC = b"BAL1"
PREDICTED = b"BAL2"
HEADER = Struct("<4sBI16s12s")
REGION = Struct("<III")
TAG = 16
MAX_BITS = 4


def _samples(wav):
    if len(wav) > MAX_WAV:
        raise ValueError("Oversized WAV")
    audio = decode_wav(wav)
    if audio.channels != 1 or audio.rate != 16000 or encode_wav(audio, audio.pcm) != wav:
        raise ValueError("Expected canonical mono 16 kHz PCM16 WAV")
    return np.frombuffer(audio.pcm, dtype="<i2").copy()


def _public_hash(samples, width, used):
    cleared = samples.copy()
    cleared[:used] &= -(1 << width)
    return sha256(cleared.tobytes()).digest()


def _read(samples, width, length):
    count = (length * 8 + width - 1) // width
    shifts = np.arange(width - 1, -1, -1, dtype=np.int16)
    return np.packbits((samples[:count, None] >> shifts) & 1).tobytes()[:length]


def _pack_predictive(segment):
    # Work modulo 2**16 so even full-scale jumps are invertible.
    diff = np.diff(segment, n=2, prepend=np.zeros(2, dtype="<i2"))
    zigzag = ((diff << 1) ^ (diff >> 15)).astype("<u2")
    planes = zigzag.view("u1").reshape(-1, 2).T.tobytes()
    return lzma.compress(planes, preset=3)


def _unpack_predictive(data, count):
    decoder = lzma.LZMADecompressor(memlimit=32 * 1024 * 1024)
    planes = decoder.decompress(data, max_length=count * 2 + 1)
    if not decoder.eof or decoder.unused_data or len(planes) != count * 2:
        raise ValueError("Invalid prediction residuals")
    raw = np.frombuffer(planes, dtype="u1").reshape(2, count).T.tobytes()
    codes = np.frombuffer(raw, dtype="<u2").astype(np.int32)
    diff = (codes >> 1) ^ -(codes & 1)
    return diff.cumsum(dtype=np.int16).cumsum(dtype=np.int16).astype("<i2").tobytes()


def seal_alias(original, spoken, first, last, password, *, predictive=True):
    source = _samples(original)
    if not 0 <= first < last <= len(source):
        raise ValueError("Invalid speech interval")
    recording = decode_wav(spoken)
    if recording.rate != 16000 or recording.channels != 1:
        raise ValueError("Expected 16 kHz mono alias")
    alias = _spoken_samples(recording)
    public = np.concatenate((source[:first], alias, source[last:]))
    if public.nbytes + 44 > MAX_WAV:
        raise ValueError("Oversized result")
    segment = source[first:last]
    magic, compressed = MAGIC, zlib.compress(segment.tobytes(), 9)
    if predictive:
        candidate = _pack_predictive(segment)
        if len(candidate) < len(compressed):
            magic, compressed = PREDICTED, candidate
    patch = REGION.pack(first, last, len(alias)) + compressed
    length = HEADER.size + len(patch) + TAG
    width = (8 * length + len(public) - 1) // len(public)
    if width > MAX_BITS:
        return None, width
    used = (8 * length + width - 1) // width
    salt, nonce = os.urandom(16), os.urandom(12)
    header = HEADER.pack(magic, width, length, salt, nonce)
    aad = header + _public_hash(public, width, used)
    packet = header + AESGCM(derive_key(password, salt)).encrypt(nonce, patch, aad)
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    padded = np.pad(bits, (0, -bits.size % width))
    shifts = np.arange(width - 1, -1, -1, dtype=np.int16)
    symbols = padded.reshape(-1, width) @ (1 << shifts)
    public[:used] = (public[:used] & -(1 << width)) | symbols
    return _pcm16(16000, public), width


def restore_alias(carrier, password):
    samples = _samples(carrier)
    for width in range(1, MAX_BITS + 1):
        if len(samples) * width < HEADER.size * 8:
            continue
        header = _read(samples, width, HEADER.size)
        magic, stored_width, length, salt, nonce = HEADER.unpack(header)
        if magic in (MAGIC, PREDICTED) and stored_width == width:
            break
    else:
        raise ValueError("Missing alias header")
    used = (length * 8 + width - 1) // width
    if used > len(samples) or length <= HEADER.size + TAG + REGION.size:
        raise ValueError("Invalid alias size")
    if int(samples[used - 1]) & ((1 << (used * width - length * 8)) - 1):
        raise ValueError("Invalid padding")
    aad = header + _public_hash(samples, width, used)
    packet = _read(samples, width, length)
    try:
        patch = AESGCM(derive_key(password, salt)).decrypt(nonce, packet[HEADER.size:], aad)
    except InvalidTag as exc:
        raise ValueError("Invalid carrier or password") from exc
    first, last, count = REGION.unpack_from(patch)
    if not first < last or not 0 < count <= len(samples) - first or (len(samples) - count + last - first) * 2 + 44 > MAX_WAV:
        raise ValueError("Invalid alias interval")
    if magic == PREDICTED:
        raw = _unpack_predictive(patch[REGION.size:], last - first)
    else:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(patch[REGION.size:], 2 * (last - first) + 1)
        if not decoder.eof or decoder.unused_data or len(raw) != 2 * (last - first):
            raise ValueError("Invalid recovery patch")
    # The lost public low bits are estimated by the midpoint of their quantization bin.
    samples[:used] = (samples[:used] & -(1 << width)) | (1 << (width - 1))
    rebuilt = np.concatenate((samples[:first], np.frombuffer(raw, dtype="<i2"), samples[first + count:]))
    return _pcm16(16000, rebuilt)
