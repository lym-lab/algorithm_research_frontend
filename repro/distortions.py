import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal


def resample(audio, source_rate, target_rate):
    if source_rate == target_rate:
        return audio
    divisor = math.gcd(source_rate, target_rate)
    return signal.resample_poly(audio, target_rate // divisor, source_rate // divisor).astype(np.float32)


def add_noise(audio, noise, snr_db):
    signal_rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
    noise_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2))
    return audio + noise * (signal_rms / max(noise_rms, 1e-12) * 10 ** (-snr_db / 20))


def compress(audio, sample_rate, codec, bitrate):
    extension, encoder = {"AAC": ("m4a", "aac"), "MP3": ("mp3", "libmp3lame")}[codec]
    with tempfile.TemporaryDirectory(prefix="alignmark-ffmpeg-") as work:
        encoded = Path(work) / f"input.{extension}"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1",
             "-i", "pipe:0", "-c:a", encoder, "-b:a", f"{bitrate}k", str(encoded)],
            input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, check=True,
        )
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(encoded), "-ar", str(sample_rate), "-ac", "1",
             "-f", "f32le", "pipe:1"], capture_output=True, check=True,
        )
    return np.frombuffer(decoded.stdout, dtype="<f4")[:len(audio)].copy()


def traditional(name, settings, audio, sample_rate, rng):
    if name == "Resampling":
        intermediate = settings["intermediate_rate"]
        result = resample(resample(audio, sample_rate, intermediate), intermediate, sample_rate)[:len(audio)]
    elif name in {"Boost Volume", "Duck Volume"}:
        result = audio * 10 ** (settings["gain_db"] / 20)
    elif name in {"Highpass", "Lowpass", "Bandpass"}:
        sections = signal.butter(settings["order"], settings["cutoff_hz"], btype=name.lower(),
                                 fs=sample_rate, output="sos")
        result = signal.sosfilt(sections, audio)
    elif name in {"AAC", "MP3"}:
        result = compress(audio, sample_rate, name, settings["bitrate_kbps"])
    elif name == "Echo":
        delay = round(sample_rate * settings["delay_ms"] / 1000)
        result = audio.copy()
        if 0 < delay < len(audio):
            result[delay:] += audio[:-delay] * settings["gain"]
    elif name == "Crop":
        kept = max(1, round(len(audio) * settings["keep_fraction"]))
        start = rng.integers(0, len(audio) - kept + 1)
        result = audio[start:start + kept]
    elif name in {"Pink Noise", "Gaussian Noise"}:
        noise = rng.standard_normal(len(audio))
        if name == "Pink Noise":
            spectrum = np.fft.rfft(noise)
            spectrum[0] = 0
            spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
            noise = np.fft.irfft(spectrum, n=len(audio))
        result = add_noise(audio, noise, settings["snr_db"])
    elif name == "Smooth":
        window = settings["window_samples"]
        result = signal.convolve(audio, np.ones(window) / window, mode="same")
    elif name == "Pitch Shift":
        import librosa
        result = librosa.effects.pitch_shift(audio, sr=sample_rate, n_steps=settings["semitones"])
    elif name == "Speed Change":
        from fractions import Fraction
        ratio = Fraction(str(settings["factor"]))
        result = signal.resample_poly(audio, ratio.denominator, ratio.numerator)
    else:
        raise KeyError(name)
    return np.clip(result, -1, 1).astype(np.float32)
