"""音频 I/O 与重采样工具（统一用 soundfile，避免 torchcodec / ffmpeg 依赖）。"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

try:
    import librosa
    _HAS_LIBROSA = True
except Exception:  # noqa: BLE001
    _HAS_LIBROSA = False

try:
    import scipy.signal  # noqa: F401
    _HAS_SCIPY = True
except Exception:  # noqa: BLE001
    _HAS_SCIPY = False


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff", ".aif", ".opus")


def load_audio(path: str, sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """读取音频 -> (float32 [n] 或 [n,ch], sr)。sr=None 表示保持原采样率。"""
    y, orig_sr = sf.read(path, always_2d=True, dtype="float32")
    if mono:
        y = y.mean(axis=1)
    if sr is not None and sr != orig_sr:
        y = resample(y, orig_sr, sr)
        orig_sr = sr
    return np.ascontiguousarray(y, dtype=np.float32), orig_sr


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """重采样。优先级：librosa（带抗混叠的高质量重采样）→ scipy 多相 → 线性插值。

    线性插值会引入混叠，对波形域水印很不友好（等于给信号加了一层低通 + 失真），
    所以只在既没有 librosa 也没有 scipy 时才用；云端镜像只装 scipy 即可。
    """
    if sr_in == sr_out:
        return y.astype(np.float32, copy=False)
    if _HAS_LIBROSA:
        # 对多通道逐通道处理
        if y.ndim == 1:
            return librosa.resample(y, orig_sr=sr_in, target_sr=sr_out).astype(np.float32)
        return np.stack([librosa.resample(y[:, c], orig_sr=sr_in, target_sr=sr_out)
                         for c in range(y.shape[1])], axis=1).astype(np.float32)
    if _HAS_SCIPY:
        from fractions import Fraction
        from scipy.signal import resample_poly
        frac = Fraction(int(sr_out), int(sr_in)).limit_denominator(2000)
        up, down = frac.numerator, frac.denominator
        if y.ndim == 1:
            return resample_poly(y, up, down).astype(np.float32)
        return np.stack([resample_poly(y[:, c], up, down)
                         for c in range(y.shape[1])], axis=1).astype(np.float32)
    # 最后兜底：线性插值（有混叠，不推荐）
    n_out = int(round(len(y) * sr_out / sr_in))
    t_in = np.arange(len(y)) / sr_in
    t_out = np.arange(n_out) / sr_out
    if y.ndim == 1:
        return np.interp(t_out, t_in, y).astype(np.float32)
    return np.stack([np.interp(t_out, t_in, y[:, c]) for c in range(y.shape[1])],
                    axis=1).astype(np.float32)


def resample_ratio(y: np.ndarray, ratio: float, sr_hint: int = 44100) -> np.ndarray:
    """按浮点比例重采样（不做采样率取整）。

    为什么必须用浮点：时标度补偿要求 ratio 精确到 1e-5 量级，
    一旦把 orig_sr 取整（44100/1.1 = 40090.9 -> 40090），十几万点之后就会累积
    出几十个采样点的漂移，扩频码完全失配（实测末段相关系数从 0.93 掉到 0.002）。
    """
    if abs(ratio - 1.0) < 1e-9:
        return y.astype(np.float32, copy=False)
    if _HAS_LIBROSA:
        if y.ndim == 1:
            return librosa.resample(y, orig_sr=float(sr_hint * ratio),
                                    target_sr=float(sr_hint)).astype(np.float32)
        return np.stack([librosa.resample(y[:, c], orig_sr=float(sr_hint * ratio),
                                          target_sr=float(sr_hint))
                         for c in range(y.shape[1])], axis=1).astype(np.float32)
    n_out = int(round(len(y) / ratio))
    t_in = np.arange(len(y)) / (sr_hint * ratio)
    t_out = np.arange(n_out) / sr_hint
    if y.ndim == 1:
        return np.interp(t_out, t_in, y).astype(np.float32)
    return np.stack([np.interp(t_out, t_in, y[:, c]) for c in range(y.shape[1])],
                    axis=1).astype(np.float32)


def save_audio(path: str, y: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    y = np.clip(y, -1.0, 1.0)
    sf.write(path, y, sr, subtype=subtype)


def list_audio(root: str) -> list[str]:
    out = []
    for dp, _dn, fn in os.walk(root):
        for f in sorted(fn):
            if f.lower().endswith(AUDIO_EXTS):
                out.append(os.path.join(dp, f))
    return sorted(out)


def snr_db(ref: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> float:
    """论文的 SNR 定义（时域）。"""
    ref = ref.astype(np.float64).ravel()
    est = est.astype(np.float64).ravel()
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    num = np.sum(ref ** 2)
    den = np.sum((est - ref) ** 2) + eps
    return float(10.0 * np.log10((num + eps) / den))


def to_int16(y: np.ndarray) -> np.ndarray:
    return np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
