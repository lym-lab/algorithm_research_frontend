"""Audio loading / writing helpers shared by adapters."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from scipy.io import wavfile

TARGET_SR = 22050


def _ffmpeg_bin() -> str | None:
    env = os.environ.get("FFMPEG_BIN")
    if env and Path(env).is_file():
        return env
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[2] / "Mel_Shield" / "Mel_shield1.0" / "MelShield" / "bin" / "ffmpeg.exe",
        here.parents[2] / "Mel_Shield" / "Mel_shield1.0" / "MelShield" / "bin" / "ffmpeg",
    ):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffmpeg")


def _read_with_soundfile(path: Path) -> Tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sr)


def _read_with_ffmpeg(path: Path) -> Tuple[np.ndarray, int]:
    exe = _ffmpeg_bin()
    if exe is None:
        raise RuntimeError("无法解码该音频：缺少 ffmpeg")
    tmp = path.with_name(path.stem + "__decoded.wav")
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(tmp)]
    subprocess.run(cmd, check=True)
    try:
        sr, audio = wavfile.read(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    return audio.astype(np.float32), int(sr)


def load_mono(path: Path) -> Tuple[np.ndarray, int]:
    try:
        return _read_with_soundfile(path)
    except Exception:
        return _read_with_ffmpeg(path)


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    if sr == target:
        return audio
    t = torch.from_numpy(audio).unsqueeze(0)
    return AF.resample(t, sr, target).squeeze(0).numpy().astype(np.float32)


def to_22k(audio: np.ndarray, sr: int) -> np.ndarray:
    return resample(audio, sr, TARGET_SR)


def write_wav(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def read_for_metrics(path: Path) -> Tuple[np.ndarray, int]:
    return load_mono(path)