"""Protect disjoint PCM intervals and reconstruct the exact original WAV."""

import argparse
from dataclasses import dataclass
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
from struct import Struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff, unique_chunk
from audio_privacy import MAX_WAV, decode_wav, derive_key, encode_wav, interval_frames, read_limited
from reversible_pcm import CapacityError, embed_expanded, extract_expanded


MAGIC = b"APA1"
OVERFLOW = b"APAO"
HEADER = Struct("<4s16s12s")
LAYOUT = Struct("<III32s")
INTERVAL = Struct("<IIB")
TAG_SIZE = 16
MAX_INTERVALS = 4096
MAX_PACKAGE = MAX_WAV + HEADER.size + TAG_SIZE + LAYOUT.size + MAX_INTERVALS * INTERVAL.size
MAX_CARRIER = MAX_WAV + MAX_PACKAGE + CHUNK_HEADER.size + 1


@dataclass(frozen=True, order=True)
class Interval:
    first: int
    last: int
    divisor: int


def _intervals(intervals, frame_count):
    intervals = list(intervals)
    if not 1 <= len(intervals) <= MAX_INTERVALS:
        raise ValueError("Expected 1 to 4096 intervals")
    for item in intervals:
        if not isinstance(item, Interval) or not all(type(value) is int for value in (item.first, item.last, item.divisor)):
            raise ValueError("Sample offsets and divisors must be integers")
    intervals.sort()
    end = 0
    for item in intervals:
        if not end <= item.first < item.last <= frame_count:
            raise ValueError("Intervals must be in bounds and cannot overlap")
        if item.divisor != 0 and not 2 <= item.divisor <= 30:
            raise ValueError("Use divisor 0 for mute or an integer from 2 to 30")
        end = item.last
    return intervals


def _pack_residue(samples, divisor):
    if not divisor:
        raw = samples.astype("<i2").tobytes()
        samples.fill(0)
        return raw
    quotient, remainder = np.divmod(samples, divisor)
    samples[:] = quotient
    shifts = np.arange((divisor - 1).bit_length() - 1, -1, -1)
    return np.packbits((remainder[:, None] >> shifts) & 1).tobytes()


def _restore_residue(samples, data, divisor):
    if not divisor:
        samples[:] = np.frombuffer(data, dtype="<i2")
        return
    width = (divisor - 1).bit_length()
    count = samples.size * width
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    weights = 1 << np.arange(width - 1, -1, -1)
    residue = bits[:count].reshape(-1, width) @ weights
    originals = samples.astype(np.int32) * divisor + residue
    if bits[count:].any() or np.any(residue >= divisor) or np.any((originals < -32768) | (originals > 32767)):
        raise ValueError("Invalid quantization residue")
    samples[:] = originals


def protect_intervals(original, intervals, password):
    if len(original) > MAX_WAV:
        raise ValueError("WAV exceeds the input size limit")
    audio = decode_wav(original)
    intervals = _intervals(intervals, audio.frames)
    chunk = unique_chunk(original, b"data")
    if chunk is None or chunk[3] - chunk[2] != len(audio.pcm):
        raise ValueError("Expected a complete PCM data chunk")
    start, end = chunk[2:4]
    prefix, suffix = original[:start], original[end:]
    pcm = np.frombuffer(audio.pcm, dtype="<i2").copy()
    records = b"".join(INTERVAL.pack(item.first, item.last, item.divisor) for item in intervals)
    residues = [_pack_residue(pcm[item.first * audio.channels:item.last * audio.channels], item.divisor)
                for item in intervals]
    public = encode_wav(audio, pcm.tobytes())
    layout = LAYOUT.pack(len(prefix), len(suffix), len(intervals), sha256(original).digest())
    message = b"".join((layout, records, prefix, suffix, *residues))
    salt, nonce = os.urandom(16), os.urandom(12)
    header = HEADER.pack(MAGIC, salt, nonce)
    sealed = AESGCM(derive_key(password, salt)).encrypt(nonce, message, header + sha256(public).digest())
    return public, header + sealed


def recover_intervals(public, package, password):
    if len(public) > MAX_WAV or not HEADER.size + TAG_SIZE <= len(package) <= MAX_PACKAGE:
        raise ValueError("Invalid WAV or recovery package size")
    header = package[:HEADER.size]
    magic, salt, nonce = HEADER.unpack(header)
    if magic != MAGIC:
        raise ValueError("Unrecognized attenuation recovery package")
    try:
        message = AESGCM(derive_key(password, salt)).decrypt(nonce, package[HEADER.size:], header + sha256(public).digest())
    except InvalidTag as exc:
        raise ValueError("Attenuation recovery authentication failed") from exc
    if len(message) < LAYOUT.size:
        raise ValueError("Incomplete recovery layout")
    prefix_size, suffix_size, count, expected = LAYOUT.unpack_from(message)
    records_end = LAYOUT.size + count * INTERVAL.size
    prefix_end = records_end + prefix_size
    offset = prefix_end + suffix_size
    if not 1 <= count <= MAX_INTERVALS or prefix_size < 44 or offset > len(message):
        raise ValueError("Invalid recovery layout")
    audio = decode_wav(public)
    records = INTERVAL.iter_unpack(message[LAYOUT.size:records_end])
    intervals = _intervals((Interval(*record) for record in records), audio.frames)
    pcm = np.frombuffer(audio.pcm, dtype="<i2").copy()
    for item in intervals:
        samples = pcm[item.first * audio.channels:item.last * audio.channels]
        width = (item.divisor - 1).bit_length() if item.divisor else 16
        end = offset + (samples.size * width + 7) // 8
        if end > len(message):
            raise ValueError("Incomplete quantization residue")
        _restore_residue(samples, message[offset:end], item.divisor)
        offset = end
    restored = message[records_end:prefix_end] + pcm.tobytes() + message[prefix_end:prefix_end + suffix_size]
    if offset != len(message) or len(restored) > MAX_WAV or sha256(restored).digest() != expected:
        raise ValueError("Restored WAV digest mismatch")
    return restored


def make_carrier(public, package):
    if len(public) > MAX_WAV or len(package) > MAX_PACKAGE or not package.startswith(MAGIC):
        raise ValueError("Invalid audio or attenuation package")
    if unique_chunk(public, OVERFLOW) is not None:
        raise ValueError("Audio already contains an attenuation recovery chunk")
    try:
        carrier, capacity = embed_expanded(public, package)
        return carrier, "pcm", capacity
    except CapacityError as exc:
        chunk = CHUNK_HEADER.pack(OVERFLOW, len(package)) + package + bytes(len(package) & 1)
        return as_riff(public[8:] + chunk), "riff", exc.capacity_bytes


def recover_carrier(carrier, password):
    if len(carrier) > MAX_CARRIER:
        raise ValueError("Carrier exceeds the size limit")
    chunk = unique_chunk(carrier, OVERFLOW)
    if chunk is None:
        return recover_intervals(*extract_expanded(carrier), password)
    _, offset, start, end, next_offset = chunk
    if next_offset != len(carrier) or (next_offset > end and carrier[end] != 0):
        raise ValueError("Invalid attenuation recovery chunk layout")
    return recover_intervals(as_riff(carrier[8:offset]), carrier[start:end], password)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    protect = commands.add_parser("protect", help="Create a single-WAV carrier")
    protect.add_argument("original", type=Path)
    protect.add_argument("intervals", type=Path, help="JSON array of objects with start, end (seconds) and divisor (0=mute)")
    protect.add_argument("output", type=Path)
    recover = commands.add_parser("recover", help="Recover the original WAV from a carrier")
    recover.add_argument("carrier", type=Path)
    recover.add_argument("output", type=Path)
    args = parser.parse_args()
    password = getpass("Recovery password: ")
    try:
        if args.command == "protect":
            original = read_limited(args.original, MAX_WAV)
            audio = decode_wav(original)
            config = json.loads(args.intervals.read_text(encoding="utf-8-sig"))
            if not isinstance(config, list) or not 1 <= len(config) <= MAX_INTERVALS:
                raise ValueError("Expected a JSON array with 1 to 4096 intervals")
            intervals = [Interval(*interval_frames(audio, str(row["start"]), str(row["end"])), row["divisor"])
                         for row in config]
            result, mode, _ = make_carrier(*protect_intervals(original, intervals, password))
        else:
            result = recover_carrier(read_limited(args.carrier, MAX_CARRIER), password)
        with args.output.open("xb") as stream:
            stream.write(result)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if args.command == "protect":
        print(f"Carrier storage: {mode}")


if __name__ == "__main__":
    _main()
