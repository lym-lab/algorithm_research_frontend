from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def _pcm_to_float(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.floating):
        return np.clip(data.astype(np.float32), -1.0, 1.0)
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    info = np.iinfo(data.dtype)
    scale = max(abs(info.min), info.max)
    return data.astype(np.float32) / float(scale)


def load_wav(path: str | Path, target_sr: int = 16000) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(Path(path))
    audio = _pcm_to_float(data)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        from math import gcd

        divisor = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // divisor, sr // divisor).astype(np.float32)
        sr = target_sr
    return sr, np.ascontiguousarray(audio, dtype=np.float32)


def save_wav(path: str | Path, audio: np.ndarray, sr: int = 16000) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    wavfile.write(output, sr, pcm)


def pcm16_roundtrip(audio: np.ndarray) -> np.ndarray:
    """Equivalent to save_wav followed by load_wav, without filesystem I/O."""
    pcm = np.round(np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.astype(np.float32) / 32768.0


def resolve_ffmpeg(explicit: str | Path | None = None) -> str:
    candidate = str(explicit) if explicit else shutil.which("ffmpeg")
    if not candidate and explicit is None:
        try:
            import imageio_ffmpeg
            candidate = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if not candidate or not Path(candidate).exists():
        raise FileNotFoundError("FFmpeg was not found; pass an explicit ffmpeg executable path")
    return candidate


def decode_with_ffmpeg(path: str | Path, target_sr: int = 16000, ffmpeg: str | Path | None = None) -> tuple[int, np.ndarray]:
    executable = resolve_ffmpeg(ffmpeg)
    with tempfile.TemporaryDirectory(prefix="n038_decode_") as tmp:
        decoded = Path(tmp) / "decoded.wav"
        subprocess.run(
            [executable, "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(target_sr), str(decoded)],
            check=True,
        )
        return load_wav(decoded, target_sr)


def load_audio(path: str | Path, target_sr: int = 16000, ffmpeg: str | Path | None = None) -> tuple[int, np.ndarray]:
    source = Path(path)
    if source.suffix.lower() == ".wav":
        return load_wav(source, target_sr)
    return decode_with_ffmpeg(source, target_sr, ffmpeg)

