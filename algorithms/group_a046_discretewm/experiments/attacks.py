"""Deterministic, recorded audio distortions for the paper and auxiliary tracks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt

from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav

PAPER = ("clean", "gaussian", "scale90", "resample_half", "resample_double",
         "mp3_64", "median3", "lowpass5k", "echo")
EXTRA = ("gaussian20", "gaussian30", "gaussian40", "pcm8", "sample_suppress", "pink", "crop100ms")
CONTROL = "unmarked"
ATTACKS = PAPER + EXTRA + (CONTROL,)


@dataclass(frozen=True)
class Attack:
    name: str
    family: str
    seed: int
    params: dict

    def metadata(self):
        return {"condition": self.name, "attack_family": self.family,
                "attack_seed": self.seed, "attack_parameters": self.params}


def plan(name, seed):
    rng = np.random.default_rng(seed)
    family = name
    params = {}
    if name == "gaussian" or name.startswith("gaussian"):
        family = "gaussian"
        params = {"snr_db": float(rng.uniform(20, 40)) if name == "gaussian" else float(name[8:])}
    elif name == "scale90":
        params = {"gain": 0.9}
    elif name.startswith("resample_"):
        family = "resample"
        params = {"intermediate_rate": SAMPLE_RATE // 2 if name.endswith("_half") else SAMPLE_RATE * 2,
                  "method": "polyphase"}
    elif name == "mp3_64":
        params = {"bitrate_kbps": 64, "encoder": "libmp3lame"}
    elif name == "median3":
        params = {"kernel": 3, "edge": "nearest"}
    elif name == "lowpass5k":
        params = {"cutoff_hz": 5000, "order": 6, "filter": "zero_phase_butterworth"}
    elif name == "echo":
        params = {"delay_ms": float(rng.uniform(100, 300)), "decay": float(rng.uniform(0.1, 0.3)),
                  "tail": "truncate_to_input"}
        params["delay_samples"] = round(params["delay_ms"] * SAMPLE_RATE / 1000)
    elif name == "pcm8":
        params = {"levels": 256}
    elif name == "sample_suppress":
        params = {"fraction": 0.001}
    elif name == "pink":
        params = {"rms_ratio": 0.1, "spectral_exponent": -1}
    elif name == "crop100ms":
        params = {"removed_samples": 2400}
    elif name not in ("clean", CONTROL):
        raise ValueError(f"Unknown attack: {name}")
    return Attack(name, family, int(seed), params)


def _noise_with_ratio(signal, noise, ratio):
    return noise * (ratio * np.sqrt(np.mean(signal ** 2)) / max(np.sqrt(np.mean(noise ** 2)), 1e-15))


def _convert_mp3(source, output):
    mp3 = output.with_suffix(".mp3")
    base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "1"]
    subprocess.run(base + ["-i", str(source), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3)],
                   capture_output=True, check=True, timeout=25)
    subprocess.run(base + ["-i", str(mp3), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a",
                           "pcm_s16le", str(output)], capture_output=True, check=True, timeout=25)
    return _read_wav(output)


def apply(attack, source, output, samples=None):
    """Return path and measured PCM metadata. Clean/control return the input path."""
    source, output = Path(source), Path(output)
    samples = _read_wav(source) if samples is None else samples
    name, params = attack.name, attack.params
    rng = np.random.default_rng(attack.seed)
    clipped = ""
    measured_snr = ""
    suppressed = ""
    if name in ("clean", CONTROL):
        target, result = source, samples
    elif name == "mp3_64":
        target, result = output, _convert_mp3(source, output)
    else:
        if attack.family == "gaussian":
            noise = _noise_with_ratio(samples, rng.standard_normal(len(samples)), 10 ** (-params["snr_db"] / 20))
            modified = samples + noise
        elif name == "scale90":
            modified = samples * params["gain"]
        elif name == "resample_half":
            modified = resample_poly(resample_poly(samples, 1, 2), 2, 1)[:len(samples)]
        elif name == "resample_double":
            modified = resample_poly(resample_poly(samples, 2, 1), 1, 2)[:len(samples)]
        elif name == "median3":
            modified = median_filter(samples, size=3, mode="nearest")
        elif name == "lowpass5k":
            modified = sosfiltfilt(butter(6, 5000, fs=SAMPLE_RATE, output="sos"), samples)
        elif name == "echo":
            shift = params["delay_samples"]
            modified = samples.copy()
            if shift < len(samples):
                modified[shift:] += params["decay"] * samples[:-shift]
        elif name == "pcm8":
            modified = np.rint((samples + 1) * 127.5) / 127.5 - 1
        elif name == "sample_suppress":
            modified = samples.copy()
            suppressed = round(len(samples) * params["fraction"])
            indices = rng.choice(len(samples), suppressed, replace=False)
            modified[indices] = 0
        elif name == "pink":
            white = np.fft.rfft(rng.standard_normal(len(samples)))
            bin_index = np.arange(len(white))
            white[0] = 0
            white[1:] /= np.sqrt(bin_index[1:])
            modified = samples + _noise_with_ratio(samples, np.fft.irfft(white, n=len(samples)), params["rms_ratio"])
        elif name == "crop100ms":
            modified = samples[params["removed_samples"]:]
        else:
            raise ValueError(f"Unknown attack: {name}")
        clipped = int(np.count_nonzero((modified < -1) | (modified > 32767 / 32768)))
        _write_wav(output, modified)
        target, result = output, _read_wav(output)
        if attack.family == "gaussian":
            measured_snr = float(10 * np.log10(max(np.dot(samples, samples), 1e-18)
                                                / max(np.dot(result - samples, result - samples), 1e-18)))
    return target, {
        "before_hz": SAMPLE_RATE, "intermediate_hz": params.get("intermediate_rate", SAMPLE_RATE),
        "after_hz": SAMPLE_RATE, "before_samples": len(samples), "after_samples": len(result),
        "clipped_samples": clipped, "measured_noise_snr_db": measured_snr, "suppressed_samples": suppressed,
    }
