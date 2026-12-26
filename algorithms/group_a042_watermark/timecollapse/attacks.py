"""Paper Table 1 timing-preserving attacks, with sampled parameters recorded."""

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from .audio import SAMPLE_RATE, fit_length


def apply_chain(audio: np.ndarray, names: list[str], rng) -> tuple[np.ndarray, list[dict]]:
    if len(set(names)) != len(names):
        raise ValueError("an attack chain must contain distinct attacks")
    x = np.asarray(audio, dtype=np.float32).copy()
    records = []
    for name in names:
        x, params = attack(x, name, rng)
        records.append({"name": name, **params})
    if not np.isfinite(x).all() or x.shape != audio.shape:
        raise ValueError("attack changed shape or produced non-finite audio")
    return x.astype(np.float32), records


def attack(x: np.ndarray, name: str, rng):
    n, sr = len(x), SAMPLE_RATE
    params = {}
    if name == "white_noise":
        snr = int(rng.integers(1, 16))
        noise = rng.normal(size=n)
        target_rms = np.sqrt(np.mean(x.astype(np.float64)**2) / (10**(snr / 10)))
        noise *= target_rms / max(np.sqrt(np.mean(noise**2)), 1e-12)
        # Normalize the sampled noise to the requested SNR, without peak clipping.
        y, params = x + noise, {"snr_db": snr}
    elif name == "pink_noise":
        spectrum = np.fft.rfft(rng.normal(size=n))
        spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(n), 1 / n))
        spectrum[0] = 0
        noise = np.fft.irfft(spectrum, n=n)
        y = x + noise * (0.01 / max(np.std(noise), 1e-12))
        params = {"std": 0.01}
    elif name in ("lowpass", "highpass"):
        cutoff = float(rng.uniform(3000, 6000)) if name == "lowpass" else 500.0
        sos = signal.butter(5, cutoff, btype="lowpass" if name == "lowpass" else "highpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, x)
        params = {"cutoff_hz": cutoff, "filter_order": 5}
    elif name == "smoothing":
        width = int(rng.integers(2, 11))
        y, params = uniform_filter1d(x, width, mode="reflect"), {"width": width}
    elif name == "resample":
        target = int(rng.choice([44100, 24000, 22050]))
        from math import gcd
        divisor = gcd(target, sr)
        y = signal.resample_poly(x, target // divisor, sr // divisor)
        y = signal.resample_poly(y, sr // divisor, target // divisor)
        y, params = fit_length(y, n), {"intermediate_hz": target}
    elif name == "amplitude":
        gain = float(rng.uniform(0.5, 1.1))
        y, params = x * gain, {"gain": gain}
    elif name == "quantization":
        levels = int(rng.choice([256, 512, 1024]))
        y = np.round((np.clip(x, -1, 1) + 1) * (levels - 1) / 2) * 2 / (levels - 1) - 1
        params = {"levels": levels}
    elif name == "dropout":
        probability = float(rng.uniform(0.005, 0.02))
        y, params = x * (rng.random(n) >= probability), {"probability": probability}
    elif name == "stft_mask":
        _, _, spectrum = signal.stft(x, fs=sr, nperseg=512, noverlap=384)
        widths = []
        for axis in (0, 1):
            width = int(rng.integers(0, min(80, spectrum.shape[axis]) + 1))
            start = int(rng.integers(spectrum.shape[axis] - width + 1))
            selection = [slice(None), slice(None)]
            selection[axis] = slice(start, start + width)
            spectrum[tuple(selection)] = 0
            widths.append({"axis": axis, "width": width, "start": start})
        _, y = signal.istft(spectrum, fs=sr, nperseg=512, noverlap=384)
        y, params = fit_length(y, n), {"masks": widths, "n_fft": 512, "hop": 128}
    elif name == "median":
        width = int(rng.choice([3, 5]))
        y, params = median_filter(x, width, mode="reflect"), {"width": width}
    else:
        raise ValueError(f"unknown attack: {name}")
    return np.asarray(y, dtype=np.float32), params
