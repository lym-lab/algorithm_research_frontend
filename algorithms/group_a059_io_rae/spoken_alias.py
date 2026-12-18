"""Authenticated, audible phrase replacement for mono PCM recordings."""

import argparse
from getpass import getpass
from hashlib import sha256
import os
from pathlib import Path
from struct import Struct
import zlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff, unique_chunk
from audio_privacy import Audio, MAX_WAV, decode_wav, derive_key, encode_wav, interval_frames, read_limited
from reversible_pcm import CapacityError, embed_expanded, extract_expanded
from alias_silence import embed_alias, extract_alias


HEADER = Struct("<4s16s12s")
PATCH = Struct("<IIII32s")
MAGIC = b"ALS1"
MAX_CARRIER = 2 * MAX_WAV + 1024


def _pcm16(rate, samples):
    raw = samples.astype("<i2").tobytes()
    return encode_wav(Audio(rate, 1, len(samples), raw), raw)


def _spoken_samples(recording):
    samples = np.frombuffer(recording.pcm, dtype="<i2")
    active = np.flatnonzero(np.abs(samples.astype(np.int32)) >= 32)
    if not active.size:
        raise ValueError("Empty spoken alias")
    margin = recording.rate // 25
    return samples[max(0, active[0] - margin):active[-1] + margin + 1]


def replace(original, spoken, start, end, password, *, use_silence=True, predictive=False):
    if max(len(original), len(spoken)) > MAX_WAV:
        raise ValueError("WAV exceeds size limit")
    source, alias = decode_wav(original), decode_wav(spoken)
    if source.channels != 1 or alias.channels != 1 or source.rate != alias.rate:
        raise ValueError("Expected two mono WAV files at the same sample rate")
    chunk = unique_chunk(original, b"data")
    if chunk is None or chunk[3] - chunk[2] != len(source.pcm):
        raise ValueError("Incomplete PCM data")
    first, last = interval_frames(source, start, end)
    pcm = np.frombuffer(source.pcm, dtype="<i2")
    replacement = _spoken_samples(alias)
    public = _pcm16(source.rate, np.concatenate((pcm[:first], replacement, pcm[last:])))
    if len(public) > MAX_WAV:
        raise ValueError("Output exceeds WAV limit")
    prefix, suffix = original[:chunk[2]], original[chunk[3]:]
    private = prefix + source.pcm[first * 2:last * 2] + suffix
    compressed = zlib.compress(private, level=9)
    layout = PATCH.pack(first, last, len(replacement), len(prefix), sha256(original).digest())
    salt, nonce = os.urandom(16), os.urandom(12)
    header = HEADER.pack(MAGIC, salt, nonce)
    value = layout + bytes([len(compressed) < len(private)]) + min((compressed, private), key=len)
    if predictive and len(prefix)==44 and not suffix:
        from bounded_alias_recovery import _pack_predictive
        candidate = layout + bytes([2]) + prefix + _pack_predictive(pcm[first:last])
        if len(candidate) < len(value):
            value = candidate
    payload = header + AESGCM(derive_key(password, salt)).encrypt(nonce, value, header + sha256(public).digest())
    capacity = 0
    encoders = [("pcm", embed_expanded)]
    if use_silence:
        encoders.append(("silence", embed_alias))
    for mode, encode in encoders:
        try:
            carrier, capacity = encode(public, payload)
            break
        except CapacityError as exc:
            capacity = max(capacity, exc.capacity_bytes)
    else:
        appended = CHUNK_HEADER.pack(MAGIC, len(payload)) + payload + bytes(len(payload) % 2)
        carrier = as_riff(public[8:] + appended)
        mode = "riff"
    return carrier, {"mode": mode, "capacity": capacity, "payload": len(payload), "raw_patch": len(private),
                     "first": first, "last": last, "alias_frames": len(replacement)}


def unpack(carrier):
    if len(carrier) > MAX_CARRIER:
        raise ValueError("Oversize carrier")
    chunk = unique_chunk(carrier, MAGIC)
    if chunk is None:
        return extract_alias(carrier) or extract_expanded(carrier)
    _, offset, begin, end, stop = chunk
    if stop != len(carrier) or (end < stop and carrier[end] != 0):
        raise ValueError("Invalid recovery chunk")
    return as_riff(carrier[8:offset]), carrier[begin:end]


def restore(carrier, password):
    public, payload = unpack(carrier)
    if len(public) > MAX_WAV or not HEADER.size + 16 + PATCH.size + 1 <= len(payload) <= MAX_WAV + 1024:
        raise ValueError("Invalid audio or patch length")
    header = payload[:HEADER.size]
    magic, salt, nonce = HEADER.unpack(header)
    if magic != MAGIC:
        raise ValueError("Unrecognized recovery record")
    try:
        value = AESGCM(derive_key(password, salt)).decrypt(nonce, payload[HEADER.size:], header + sha256(public).digest())
    except InvalidTag as exc:
        raise ValueError("Wrong password or changed audio") from exc
    first, last, frames, prefix, digest = PATCH.unpack_from(value)
    audio = decode_wav(public)
    flag, raw = value[PATCH.size], value[PATCH.size + 1:]
    if flag == 1:
        reader = zlib.decompressobj()
        raw = reader.decompress(raw, MAX_WAV + 1)
        if not reader.eof or reader.unused_data or len(raw) > MAX_WAV:
            raise ValueError("Invalid compressed patch")
    elif flag == 2:
        from bounded_alias_recovery import _unpack_predictive
        if prefix != 44 or not 0 < last-first <= (MAX_WAV-44)//2:
            raise ValueError("Invalid predictive patch")
        raw = raw[:prefix] + _unpack_predictive(raw[prefix:], last-first)
    elif flag:
        raise ValueError("Invalid patch format")
    split = prefix + 2 * (last - first)
    if audio.channels != 1 or first >= last or first + frames > audio.frames or not 44 <= prefix < split <= len(raw):
        raise ValueError("Invalid patch boundaries")
    restored = (raw[:prefix] + audio.pcm[:first * 2] + raw[prefix:split]
                + audio.pcm[(first + frames) * 2:] + raw[split:])
    if len(restored) > MAX_WAV or sha256(restored).digest() != digest:
        raise ValueError("Restored file digest mismatch")
    return restored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("replace")
    make.add_argument("original", type=Path)
    make.add_argument("spoken", type=Path)
    make.add_argument("start")
    make.add_argument("end")
    reverse = commands.add_parser("restore")
    reverse.add_argument("carrier", type=Path)
    for command in (make, reverse):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    password = getpass("Recovery password: ")
    if args.action == "replace":
        original = read_limited(args.original, MAX_WAV)
        result, info = replace(original, read_limited(args.spoken, MAX_WAV), args.start, args.end, password)
        if restore(result, password) != original:
            parser.error("Recovery verification failed")
    else:
        result = restore(read_limited(args.carrier, MAX_CARRIER), password)
    with args.output.open("xb") as stream:
        stream.write(result)
