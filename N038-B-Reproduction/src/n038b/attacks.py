from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.signal import butter, resample, sosfilt

from .audio import load_wav, resolve_ffmpeg, save_wav


def additive_noise(audio: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    signal = np.asarray(audio, dtype=np.float32)
    power = float(np.mean(signal.astype(np.float64) ** 2))
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = np.random.default_rng(seed).normal(0.0, np.sqrt(noise_power), signal.shape)
    return np.clip(signal + noise, -1.0, 1.0).astype(np.float32)


def gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    return np.clip(np.asarray(audio, dtype=np.float32) * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)


def lowpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float, order: int = 6) -> np.ndarray:
    sos = butter(order, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
    return sosfilt(sos, np.asarray(audio, dtype=np.float32)).astype(np.float32)


def highpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float, order: int = 6) -> np.ndarray:
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    return sosfilt(sos, np.asarray(audio, dtype=np.float32)).astype(np.float32)


def time_scale(audio: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0:
        raise ValueError("factor must be positive")
    values = np.asarray(audio, dtype=np.float32)
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Pitch-preserving time scaling requires librosa") from exc
    return librosa.effects.time_stretch(values, rate=factor).astype(np.float32)


def pitch_shift(audio: np.ndarray, semitones: float, sample_rate: int = 16000) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32)
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Duration-preserving pitch shifting requires librosa") from exc
    return librosa.effects.pitch_shift(values, sr=sample_rate, n_steps=semitones).astype(np.float32)


def crop(audio: np.ndarray, fraction: float, position: str = "middle", preserve_length: bool = True) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32)
    count = int(round(len(values) * fraction))
    if not 0 <= count < len(values):
        raise ValueError("fraction must remove between 0 and all samples")
    if position == "start":
        start = 0
    elif position == "end":
        start = len(values) - count
    elif position == "middle":
        start = (len(values) - count) // 2
    else:
        raise ValueError("position must be start, middle, or end")
    if preserve_length:
        result = values.copy()
        result[start : start + count] = 0.0
        return result
    return np.concatenate((values[:start], values[start + count :])).astype(np.float32)


def jitter(audio: np.ndarray, probability: float, seed: int = 0) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32)
    if not 0 <= probability < 1:
        raise ValueError("probability must be in [0, 1)")
    rng = np.random.default_rng(seed)
    keep = rng.random(len(values)) >= probability / 2
    reduced = values[keep]
    insert_count = len(values) - len(reduced)
    if insert_count > 0 and len(reduced) > 0:
        locations = rng.integers(0, len(reduced), insert_count)
        reduced = np.insert(reduced, locations, reduced[locations])
    return reduced[: len(values)].astype(np.float32)


def pcm16_quantize(audio: np.ndarray) -> np.ndarray:
    """A48-compatible PCM16 grid: floor(x*32768), clipped, then /32768.

    A's frozen pipeline (core.pcm) defines its PCM16 representation this way.
    Keeping the same quantizer before and after attacks avoids introducing an
    extra one-LSB mismatch that would make the attack table incomparable with
    the clean validation/test rows.
    """
    values = np.asarray(audio, dtype=np.float64)
    return np.clip(np.floor(values * 32768.0), -32768.0, 32767.0) / 32768.0


def requantize(audio: np.ndarray, bits: int) -> np.ndarray:
    if not 2 <= bits <= 24:
        raise ValueError("bits must be in [2, 24]")
    levels = float(2 ** (bits - 1) - 1)
    return (np.round(np.clip(audio, -1.0, 1.0) * levels) / levels).astype(np.float32)


def mp3_roundtrip(audio: np.ndarray, sample_rate: int, bitrate_kbps: int, ffmpeg: str | Path | None = None) -> np.ndarray:
    executable = resolve_ffmpeg(ffmpeg)
    with tempfile.TemporaryDirectory(prefix="n038_mp3_") as tmp:
        source = Path(tmp) / "source.wav"
        encoded = Path(tmp) / "attack.mp3"
        decoded = Path(tmp) / "decoded.wav"
        save_wav(source, audio, sample_rate)
        subprocess.run(
            [executable, "-v", "error", "-y", "-i", str(source), "-b:a", f"{bitrate_kbps}k", str(encoded)],
            check=True,
        )
        subprocess.run(
            [executable, "-v", "error", "-y", "-i", str(encoded), "-ac", "1", "-ar", str(sample_rate), str(decoded)],
            check=True,
        )
        _, result = load_wav(decoded, sample_rate)
        return result


ATTACKS = {
    "noise": additive_noise,
    "gain": gain,
    "lowpass": lowpass,
    "highpass": highpass,
    "time_scale": time_scale,
    "pitch_shift": pitch_shift,
    "crop": crop,
    "jitter": jitter,
    "requantize": requantize,
    "mp3": mp3_roundtrip,
}


EXTENDED = ('noise30','noise20','noise10','gain_minus6','pitch_plus2',
            'jitter_001','delete_05','mute_middle_05')


def random_crop(audio, fraction, seed):
    """Delete a uniformly positioned contiguous span, then pad only at the end."""
    count = round(len(audio) * fraction)
    if not 0 < count < len(audio):
        raise ValueError('Invalid crop length')
    offset = int(np.random.default_rng(seed).integers(0, len(audio)-count+1))
    return np.pad(np.concatenate((audio[:offset], audio[offset+count:])), (0,count))


def extended_variants(x, seed):
    for db in (30,20,10):
        yield 'noise'+str(db), additive_noise(x, db, seed)
    yield 'gain_minus6', gain(x,-6)
    yield 'pitch_plus2', pitch_shift(x,2)
    yield 'jitter_001', jitter(x,.001,seed)
    yield 'delete_05', random_crop(x,.05,seed)
    yield 'mute_middle_05', crop(x,.05)

