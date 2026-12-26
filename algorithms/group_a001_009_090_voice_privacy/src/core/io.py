"""音频 I/O：统一成 float32 / 单声道 / 指定采样率，并做 manifest 读写。"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Audio:
    wav: np.ndarray  # float32, shape=(n,), 取值 [-1, 1]
    sr: int

    @property
    def duration(self) -> float:
        return len(self.wav) / float(self.sr)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio(path: str, sr: int | None = None, mono: bool = True) -> Audio:
    """用 soundfile 优先读，失败回退 librosa（支持 mp3/m4a 需要 ffmpeg）。"""
    try:
        import soundfile as sf

        wav, native_sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001
        import librosa

        wav, native_sr = librosa.load(path, sr=None, mono=mono)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32) if mono else wav
    audio = Audio(wav=wav, sr=int(native_sr))
    if sr is not None and sr != audio.sr:
        audio = resample(audio, sr)
    return audio


def resample(audio: Audio, sr: int) -> Audio:
    if sr == audio.sr:
        return audio
    import torch
    import torchaudio

    t = torch.from_numpy(audio.wav).unsqueeze(0)
    out = torchaudio.transforms.Resample(orig_freq=audio.sr, new_freq=sr)(t)
    return Audio(wav=out.squeeze(0).numpy().astype(np.float32), sr=sr)


def save_audio(path: str, audio: Audio) -> str:
    import soundfile as sf

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, np.clip(audio.wav, -1.0, 1.0), audio.sr, subtype="PCM_16")
    return path


def write_manifest(path: str, rows: list[dict]) -> str:
    """按 path 升序固定排序写 jsonl，保证 hash 稳定。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = sorted(rows, key=lambda r: r["path"])
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def read_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest_sha256(path: str) -> str:
    return sha256_file(path)
