"""音频 I/O 与输入强校验模块 (分工 B)

对齐 A 的 README 与协作规范要求：
- 读取：严格限定 44.1 kHz、双声道、16-bit PCM WAV，返回 float64[samples, 2]，不暗中重采样。
- 保存：显式检查有限值、形状与 PCM16 合法范围 [-1.0, 32767/32768]；默认不静默削波，
  可通过 allow_clip=True 显式削波并在返回的 write_stats 中记录削波采样点数。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .engine_adapter import ServiceError

SUPPORTED_SAMPLE_RATE = 44100
SUPPORTED_CHANNELS = 2
PCM16_MAX_FLOAT = 32767.0 / 32768.0


def validate_stereo_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if int(sample_rate) != SUPPORTED_SAMPLE_RATE:
        raise ServiceError(
            "UNSUPPORTED_AUDIO",
            f"首版仅支持 {SUPPORTED_SAMPLE_RATE} Hz 采样率，当前为 {sample_rate} Hz（请先在外部显式预处理并记录）",
            415,
            {"sample_rate": int(sample_rate)},
        )
    arr = np.asarray(audio)
    if arr.ndim != 2 or arr.shape[1] != SUPPORTED_CHANNELS or arr.shape[0] == 0:
        raise ServiceError(
            "UNSUPPORTED_AUDIO",
            f"首版仅支持非空双声道立体声 shape=(N, 2)，当前形状为 {arr.shape}",
            415,
            {"shape": list(arr.shape)},
        )
    arr = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ServiceError("UNSUPPORTED_AUDIO", "音频包含 NaN 或 Inf 非法数值", 415)
    return arr


def read_stereo_wav(path: Path | str) -> tuple[np.ndarray, int]:
    """读取 44.1 kHz、16-bit PCM 双声道 WAV 为 float64[samples, 2]。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise ServiceError("UNSUPPORTED_AUDIO", f"音频文件不存在: {p.name}", 415)

    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(p))
        if info.format != "WAV":
            raise ServiceError("UNSUPPORTED_AUDIO", f"首版仅支持 WAV 格式，当前为 {info.format}", 415)
        if info.subtype != "PCM_16":
            raise ServiceError("UNSUPPORTED_AUDIO", f"首版仅支持 16-bit PCM WAV (PCM_16)，当前为 {info.subtype}", 415)
        if info.samplerate != SUPPORTED_SAMPLE_RATE:
            raise ServiceError("UNSUPPORTED_AUDIO", f"首版仅支持 44100 Hz，当前为 {info.samplerate} Hz", 415)
        if info.channels != SUPPORTED_CHANNELS:
            raise ServiceError("UNSUPPORTED_AUDIO", f"首版仅支持双声道，当前为 {info.channels} 声道", 415)
        data, sr = sf.read(str(p), dtype="float64", always_2d=True)
        return validate_stereo_audio(data, sr), int(sr)
    except ServiceError:
        raise
    except ImportError:
        from scipy.io import wavfile

        try:
            sr, data = wavfile.read(str(p))
        except Exception as exc:
            raise ServiceError("UNSUPPORTED_AUDIO", f"无法解析 WAV 文件: {exc}", 415) from exc
        if data.dtype != np.int16:
            raise ServiceError("UNSUPPORTED_AUDIO", f"首版仅支持 16-bit PCM WAV (int16)，当前为 {data.dtype}", 415)
        arr = data.astype(np.float64) / 32768.0
        return validate_stereo_audio(arr, sr), int(sr)
    except Exception as exc:
        raise ServiceError("UNSUPPORTED_AUDIO", f"无法解析 WAV 文件: {exc}", 415) from exc


def write_stereo_wav(
    path: Path | str,
    audio: np.ndarray,
    sample_rate: int = SUPPORTED_SAMPLE_RATE,
    *,
    allow_clip: bool = False,
) -> dict[str, Any]:
    """将 float64[samples, 2] 写入 PCM16 WAV。默认越界报错，不静默削波。"""
    arr = validate_stereo_audio(audio, sample_rate)
    out_of_range = (arr < -1.0) | (arr > PCM16_MAX_FLOAT)
    oor_count = int(np.sum(out_of_range))
    peak_abs = float(np.max(np.abs(arr)))

    if oor_count > 0 and not allow_clip:
        raise ServiceError(
            "PCM16_RANGE_EXCEEDED",
            f"音频幅值超出 PCM16 范围 [-1.0, {PCM16_MAX_FLOAT:.6f}]（越界点数 {oor_count}，峰值 {peak_abs:.6f}）",
            422,
            {"out_of_range_samples": oor_count, "peak_abs": peak_abs},
        )

    to_write = np.clip(arr, -1.0, PCM16_MAX_FLOAT) if oor_count > 0 else arr
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    try:
        import soundfile as sf  # type: ignore

        sf.write(str(p), to_write, int(sample_rate), subtype="PCM_16", format="WAV")
    except ImportError:
        from scipy.io import wavfile

        pcm16 = np.round(to_write * 32768.0).clip(-32768, 32767).astype(np.int16)
        wavfile.write(str(p), int(sample_rate), pcm16)

    return {
        "path": str(p),
        "sample_rate": int(sample_rate),
        "samples": int(arr.shape[0]),
        "duration_s": round(arr.shape[0] / float(sample_rate), 4),
        "peak_abs": round(peak_abs, 6),
        "clipped_samples": oor_count if allow_clip else 0,
    }


def compute_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
