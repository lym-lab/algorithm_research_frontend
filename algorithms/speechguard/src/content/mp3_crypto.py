from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from Crypto.Cipher import AES

_BITRATE_MPEG1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
_BITRATE_MPEG2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
_VER = {
    0b11: ([44100, 48000, 32000], 1152),
    0b10: ([22050, 24000, 16000], 576),
    0b00: ([11025, 12000, 8000], 576),
}


@dataclass
class Mp3Frame:
    off: int
    hdr_len: int
    size: int
    samples: int
    sr: int

    @property
    def body_off(self) -> int:
        return self.off + self.hdr_len

    @property
    def body_len(self) -> int:
        return self.size - self.hdr_len

    @property
    def dur(self) -> float:
        return self.samples / self.sr


@dataclass
class Mp3Doc:
    data: bytes
    frames: list[Mp3Frame]
    tag_bytes: int
    tag_v1_bytes: int

    def frame_times(self) -> list[tuple[float, float]]:
        out, acc = [], 0.0
        for f in self.frames:
            out.append((acc, acc + f.dur))
            acc += f.dur
        return out


def parse(data: bytes) -> Mp3Doc:
    n = len(data)
    tag2 = 0
    if data[:3] == b"ID3" and n >= 10:
        size = ((data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 |
                (data[8] & 0x7F) << 7 | (data[9] & 0x7F))
        tag2 = 10 + size
    tag1 = 128 if n >= 128 and data[-3:] == b"TAG" else 0

    frames: list[Mp3Frame] = []
    i, body_end = tag2, n - tag1
    while i < body_end - 3:
        if data[i] != 0xFF or (data[i + 1] & 0xE0) != 0xE0:
            raise ValueError(f"MP3 parse: bad sync at byte {i}")
        ver = (data[i + 1] >> 3) & 0x03
        layer = (data[i + 1] >> 1) & 0x03
        prot = data[i + 1] & 0x01
        if layer != 0x01 or ver not in _VER:
            raise ValueError(f"MP3 parse: unsupported layer/version at {i}")
        br_i = (data[i + 2] >> 4) & 0x0F
        sr_i = (data[i + 2] >> 2) & 0x03
        pad = (data[i + 2] >> 1) & 0x01
        if sr_i == 3 or br_i in (0, 15):
            raise ValueError(f"MP3 parse: bad bitrate/sr index at {i}")
        sr_tab, n_per_frame = _VER[ver]
        sr = sr_tab[sr_i]
        kbps = (_BITRATE_MPEG1_L3 if ver == 0b11 else _BITRATE_MPEG2_L3)[br_i]
        size = n_per_frame // 8 * kbps * 1000 // sr + pad
        hdr = 4 + (0 if prot else 2)
        if size <= hdr or i + size > body_end:
            raise ValueError(f"MP3 parse: frame at {i} size {size} invalid")
        frames.append(Mp3Frame(i, hdr, size, n_per_frame, sr))
        i += size
    return Mp3Doc(data, frames, tag2, tag1)


def time_spans_to_frames(doc: Mp3Doc,
                         spans: list[tuple[float, float]]) -> list[tuple[int, int]]:
    if not doc.frames:
        raise ValueError("MP3 has no data frames")
    Td = doc.frames[0].dur
    last = len(doc.frames) - 1
    out = []
    for ts, te in spans:
        fs = min(max(int(np.floor(ts / Td)), 0), last)
        fe = min(max(int(np.ceil(te / Td)) - 1, fs), last)
        out.append((fs, fe))
    return out


def _ctr(key: bytes, obj_index: int, data: bytes, decrypt: bool = False) -> bytes:
    nonce = obj_index.to_bytes(8, "big")
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce, initial_value=b"\0" * 8)
    return cipher.decrypt(data) if decrypt else cipher.encrypt(data)


def _apply(doc: Mp3Doc, ranges: list[tuple[int, int]], keys: list[bytes],
           mode: str) -> bytes:
    buf = bytearray(doc.data)
    for j, (fs, fe) in enumerate(ranges):
        slices = [(doc.frames[i].body_off, doc.frames[i].body_off + doc.frames[i].body_len)
                  for i in range(fs, fe + 1)]
        if mode == "quiet":
            for a, b in slices:
                buf[a:b] = bytes(b - a)
            continue
        plain = b"".join(bytes(buf[a:b]) for a, b in slices)
        res = _ctr(keys[j % len(keys)], j, plain, decrypt=(mode == "decrypt"))
        off = 0
        for a, b in slices:
            buf[a:b] = res[off:off + (b - a)]
            off += b - a
    return bytes(buf)


def encrypt_mp3(data: bytes, ranges: list[tuple[int, int]],
                keys: list[bytes]) -> bytes:
    return _apply(parse(data), ranges, keys, "encrypt")


def decrypt_mp3(data: bytes, ranges: list[tuple[int, int]],
                keys: list[bytes]) -> bytes:
    return _apply(parse(data), ranges, keys, "decrypt")


def quiet_mp3(data: bytes, ranges: list[tuple[int, int]]) -> bytes:
    return _apply(parse(data), ranges, [], "quiet")


def encode_mp3(wav_path: str, out_path: str, kbps: int = 128, sr: int = 44100,
               ffmpeg: str | None = None) -> str:
    from src.ffmpeg_util import find_ffmpeg
    ff = ffmpeg or find_ffmpeg()
    subprocess.run([ff, "-y", "-v", "error", "-i", wav_path,
                    "-ar", str(sr), "-ac", "1", "-b:a", f"{kbps}k", out_path],
                   check=True)
    return out_path
