"""音频鲁棒性与失同步攻击模拟库 (分工 B)

覆盖：
- 普通攻击：none、awgn、amp_scale、lpf、mp3 (需 ffmpeg)
- 失同步攻击：jitter、fourier_resample (与 A 的 A8-3 保持一致)、time_scale (保音调)、pitch_scale (保时长)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy
from scipy import signal

from .audio_io import PCM16_MAX_FLOAT, read_stereo_wav, validate_stereo_audio, write_stereo_wav
from .engine_adapter import ServiceError


@dataclass(frozen=True)
class AttackSpec:
    name: Literal[
        "none",
        "awgn",
        "amp_scale",
        "lpf",
        "mp3",
        "jitter",
        "fourier_resample",
        "time_scale",
        "pitch_scale",
    ]
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 42


@dataclass
class AttackResult:
    audio: np.ndarray
    sample_rate: int
    spec: AttackSpec
    metadata: dict[str, Any] = field(default_factory=dict)


def _attack_awgn(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(audio ** 2))
    if sig_power <= 1e-12:
        return audio.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape)
    return np.clip(audio + noise, -1.0, PCM16_MAX_FLOAT)


def _attack_amp_scale(audio: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0:
        raise ServiceError("INVALID_ARGUMENT", f"amp_scale factor 必须 > 0，当前为 {factor}", 400)
    return np.clip(audio * float(factor), -1.0, PCM16_MAX_FLOAT)


def _attack_lpf(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 4000.0, order: int = 6) -> np.ndarray:
    nyq = 0.5 * sample_rate
    wn = cutoff_hz / nyq
    if not (0.0 < wn < 1.0):
        raise ServiceError("INVALID_ARGUMENT", f"cutoff_hz 必须在 (0, {nyq}) 内", 400)
    sos = signal.butter(order, wn, btype="low", output="sos")
    out = np.empty_like(audio)
    for ch in range(audio.shape[1]):
        out[:, ch] = signal.sosfiltfilt(sos, audio[:, ch])
    return np.clip(out, -1.0, PCM16_MAX_FLOAT)


def _attack_mp3(audio: np.ndarray, sample_rate: int, bitrate_kbps: int = 128) -> tuple[np.ndarray, dict[str, Any]]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("未检测到 ffmpeg，无法执行 MP3 压缩攻击")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        mp3_path = Path(tmpdir) / "tmp.mp3"
        out_wav = Path(tmpdir) / "out.wav"
        write_stereo_wav(in_wav, audio, sample_rate, allow_clip=True)
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(in_wav), "-b:a", f"{int(bitrate_kbps)}k", str(mp3_path)],
            check=True,
        )
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", str(sample_rate), "-ac", "2", str(out_wav)],
            check=True,
        )
        attacked, sr = read_stereo_wav(out_wav)
    return attacked, {"backend": "ffmpeg", "bitrate_kbps": int(bitrate_kbps), "decoded_sr": sr}


def _attack_jitter(audio: np.ndarray, ratio: float, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    if not (0.0 <= ratio < 0.5):
        raise ServiceError("INVALID_ARGUMENT", f"jitter ratio 应在 [0, 0.5) 内，当前为 {ratio}", 400)
    n = audio.shape[0]
    if ratio == 0.0:
        return audio.copy(), {"dropped": 0, "duplicated": 0}
    u = rng.random(n)
    drop_t = ratio / 2.0
    indices: list[int] = []
    dropped = 0
    duplicated = 0
    for i in range(n):
        if u[i] < drop_t:
            dropped += 1
            continue
        indices.append(i)
        if u[i] < ratio:
            indices.append(i)
            duplicated += 1
    return audio[np.asarray(indices, dtype=np.int64)], {"dropped": dropped, "duplicated": duplicated}


def _attack_fourier_resample(audio: np.ndarray, scale_percent: float) -> tuple[np.ndarray, dict[str, Any]]:
    """与 A 的 A8-3 实验完全一致的整体 Fourier 重采样（改变时长与音调）。"""
    if scale_percent <= 0:
        raise ServiceError("INVALID_ARGUMENT", f"scale_percent 必须 > 0，当前为 {scale_percent}", 400)
    target_samples = max(1, int(round(audio.shape[0] * (float(scale_percent) / 100.0))))
    out = signal.resample(audio, target_samples, axis=0, window=None)
    return np.clip(out.astype(np.float64), -1.0, PCM16_MAX_FLOAT), {
        "scale_percent": float(scale_percent),
        "backend": f"scipy.signal.resample-{scipy.__version__}",
    }


def _phase_vocoder_time_stretch_1d(x: np.ndarray, rate: float, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    _, _, Zxx = signal.stft(x, nperseg=n_fft, noverlap=n_fft - hop_length, boundary="zeros")
    n_bins, n_frames = Zxx.shape
    time_steps = np.arange(0, n_frames - 1, rate, dtype=np.float64)
    if time_steps.size == 0:
        return x.copy()
    omega = 2.0 * np.pi * np.arange(n_bins) * hop_length / n_fft
    phase_acc = np.angle(Zxx[:, 0])
    out_spec = np.zeros((n_bins, time_steps.size), dtype=np.complex128)
    for idx, step in enumerate(time_steps):
        i0 = int(np.floor(step))
        i1 = min(i0 + 1, n_frames - 1)
        frac = step - i0
        mag = (1.0 - frac) * np.abs(Zxx[:, i0]) + frac * np.abs(Zxx[:, i1])
        dphi = np.angle(Zxx[:, i1]) - np.angle(Zxx[:, i0]) - omega
        dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
        phase_acc = phase_acc + omega + dphi
        out_spec[:, idx] = mag * np.exp(1j * phase_acc)
    _, y = signal.istft(out_spec, nperseg=n_fft, noverlap=n_fft - hop_length)
    return y


def _attack_time_scale(audio: np.ndarray, scale_percent: float) -> tuple[np.ndarray, dict[str, Any]]:
    """保持音调的时间伸缩 (TS)：scale_percent=90 缩短到 90%，110 拉长到 110%。"""
    if scale_percent <= 0:
        raise ServiceError("INVALID_ARGUMENT", f"scale_percent 必须 > 0，当前为 {scale_percent}", 400)
    target_len = max(1, int(round(audio.shape[0] * (scale_percent / 100.0))))
    rate = 100.0 / float(scale_percent)
    ch_outs = []
    try:
        import librosa  # type: ignore

        for ch in range(audio.shape[1]):
            y = librosa.effects.time_stretch(audio[:, ch].astype(np.float64), rate=rate)
            y = y[:target_len] if len(y) >= target_len else np.pad(y, (0, target_len - len(y)))
            ch_outs.append(y)
        backend = f"librosa-{librosa.__version__}"
    except Exception:
        for ch in range(audio.shape[1]):
            y = _phase_vocoder_time_stretch_1d(audio[:, ch], rate=rate)
            y = y[:target_len] if len(y) >= target_len else np.pad(y, (0, target_len - len(y)))
            ch_outs.append(y)
        backend = f"scipy-phase-vocoder-{scipy.__version__}"

    out = np.clip(np.column_stack(ch_outs), -1.0, PCM16_MAX_FLOAT)
    return out, {"scale_percent": float(scale_percent), "backend": backend}


def _attack_pitch_scale(audio: np.ndarray, scale_percent: float, sample_rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    """保持总时长的音调缩放 (PS)。"""
    if scale_percent <= 0:
        raise ServiceError("INVALID_ARGUMENT", f"scale_percent 必须 > 0，当前为 {scale_percent}", 400)
    orig_len = audio.shape[0]
    ratio = float(scale_percent) / 100.0
    n_steps = 12.0 * np.log2(ratio)
    ch_outs = []
    try:
        import librosa  # type: ignore

        for ch in range(audio.shape[1]):
            y = librosa.effects.pitch_shift(audio[:, ch].astype(np.float64), sr=sample_rate, n_steps=n_steps)
            ch_outs.append(y[:orig_len] if len(y) >= orig_len else np.pad(y, (0, orig_len - len(y))))
        backend = f"librosa-{librosa.__version__}"
    except Exception:
        stretched, _ = _attack_time_scale(audio, scale_percent=scale_percent)
        x_old = np.linspace(0.0, 1.0, stretched.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, orig_len, endpoint=False)
        for ch in range(audio.shape[1]):
            ch_outs.append(np.interp(x_new, x_old, stretched[:, ch]))
        backend = f"scipy-phase-vocoder-resample-{scipy.__version__}"

    out = np.clip(np.column_stack(ch_outs), -1.0, PCM16_MAX_FLOAT)
    return out, {"scale_percent": float(scale_percent), "semitones": round(float(n_steps), 4), "backend": backend}


def apply_attack(audio: np.ndarray, sample_rate: int, attack: AttackSpec) -> AttackResult:
    arr = validate_stereo_audio(audio, sample_rate)
    rng = np.random.default_rng(attack.seed)
    extra: dict[str, Any] = {}

    if attack.name == "none":
        out = arr.copy()
    elif attack.name == "awgn":
        snr_db = float(attack.params.get("snr_db", 20.0))
        out = _attack_awgn(arr, snr_db=snr_db, rng=rng)
        extra["snr_db"] = snr_db
    elif attack.name == "amp_scale":
        factor = float(attack.params.get("factor", 0.8))
        out = _attack_amp_scale(arr, factor=factor)
        extra["factor"] = factor
    elif attack.name == "lpf":
        cutoff_hz = float(attack.params.get("cutoff_hz", 4000.0))
        order = int(attack.params.get("order", 6))
        out = _attack_lpf(arr, sample_rate=sample_rate, cutoff_hz=cutoff_hz, order=order)
        extra.update({"cutoff_hz": cutoff_hz, "order": order})
    elif attack.name == "mp3":
        bitrate_kbps = int(attack.params.get("bitrate_kbps", 128))
        out, extra = _attack_mp3(arr, sample_rate=sample_rate, bitrate_kbps=bitrate_kbps)
    elif attack.name == "jitter":
        ratio = float(attack.params.get("ratio", 0.01))
        out, extra = _attack_jitter(arr, ratio=ratio, rng=rng)
        extra["ratio"] = ratio
    elif attack.name == "fourier_resample":
        scale_percent = float(attack.params.get("scale_percent", 90.0))
        out, extra = _attack_fourier_resample(arr, scale_percent=scale_percent)
    elif attack.name == "time_scale":
        scale_percent = float(attack.params.get("scale_percent", 90.0))
        out, extra = _attack_time_scale(arr, scale_percent=scale_percent)
    elif attack.name == "pitch_scale":
        scale_percent = float(attack.params.get("scale_percent", 90.0))
        out, extra = _attack_pitch_scale(arr, scale_percent=scale_percent, sample_rate=sample_rate)
    else:
        raise ServiceError("INVALID_ARGUMENT", f"不支持的攻击类型: {attack.name}", 400)

    metadata = {
        "attack_name": attack.name,
        "params": dict(attack.params),
        "seed": int(attack.seed),
        "orig_samples": int(arr.shape[0]),
        "attacked_samples": int(out.shape[0]),
        "length_ratio": round(out.shape[0] / float(arr.shape[0]), 6),
        "sample_rate": int(sample_rate),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        **extra,
    }
    return AttackResult(audio=out.astype(np.float64, copy=False), sample_rate=int(sample_rate), spec=attack, metadata=metadata)
