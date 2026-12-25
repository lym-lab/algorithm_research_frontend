"""Content-preserving operations (CPOs) used to evaluate robustness.

Common attacks (Sect. 4.3)
    RS  resample 16k -> 8k -> 16k
    RQ  re-quantise 16 bit -> 8 bit -> 16 bit
    EA  echo addition, 20 % amplitude, 0.5 s delay
    LF  low-pass filter, cut-off 6 kHz and 4 kHz
    N   additive white noise, SNR 10 / 20 / 30 dB
    AS  amplitude scaling 0.8 / 0.9 / 1.1 / 1.2
    MP3 MP3 compression at 128 kbps and 64 kbps

De-synchronisation attacks (Sect. 4.4)
    J   jittering: randomly delete 1 or 2 samples out of every 10 samples
    TS  time scaling by 0.8 / 0.9 / 1.1 / 1.2 (pitch preserved)
    PS  pitch scaling by 0.8 / 0.9 / 1.1 / 1.2 (duration preserved)
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave
from typing import Dict, List, Optional

import numpy as np
from scipy.signal import resample_poly, butter, sosfilt

__all__ = [
    "COMMON_ATTACKS",
    "DESYNC_ATTACKS",
    "apply_attack",
    "resample_roundtrip",
    "requantize",
    "echo_add",
    "low_pass",
    "add_white_noise",
    "amplitude_scale",
    "mp3_compress",
    "jitter",
    "time_scale",
    "pitch_scale",
    "wechat_like_recompress",
]


# ---------------------------------------------------------------------------
# common CPOs
# ---------------------------------------------------------------------------
def resample_roundtrip(x: np.ndarray, fs: int = 16000, mid_fs: int = 8000) -> np.ndarray:
    """16 kHz -> 8 kHz -> 16 kHz resampling."""
    x = np.asarray(x, dtype=float)
    up, down = mid_fs, fs
    y = resample_poly(x, up, down)
    z = resample_poly(y, down, up)
    n = len(x)
    return z[:n] if len(z) >= n else np.pad(z, (0, n - len(z)))


def requantize(x: np.ndarray, fs: int = 16000, bits: int = 8) -> np.ndarray:
    """16 bit -> ``bits`` bit -> 16 bit re-quantisation."""
    x = np.asarray(x, dtype=float)
    peak = float(np.max(np.abs(x))) or 1.0
    scale = (2 ** (bits - 1) - 1) / peak
    q = np.round(x * scale) / scale
    return q


def echo_add(x: np.ndarray, fs: int = 16000, delay: float = 0.5, amp: float = 0.2) -> np.ndarray:
    """Add an echo with 20 % amplitude and 0.5 s delay."""
    x = np.asarray(x, dtype=float)
    d = int(delay * fs)
    y = x.copy()
    if d < len(x):
        y[d:] += amp * x[: len(x) - d]
    return y


def low_pass(x: np.ndarray, fs: int = 16000, cutoff: float = 6000.0, order: int = 6) -> np.ndarray:
    """Butterworth low-pass filter with the given cut-off frequency."""
    x = np.asarray(x, dtype=float)
    sos = butter(order, cutoff / (fs / 2), btype="low", output="sos")
    return sosfilt(sos, x)


def add_white_noise(x: np.ndarray, fs: int = 16000, snr_db: float = 30.0,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Additive white noise at the requested SNR."""
    x = np.asarray(x, dtype=float)
    rng = rng or np.random.default_rng(0)
    sig_power = float(np.mean(x**2))
    if sig_power <= 0:
        return x
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(x))
    return x + noise


def amplitude_scale(x: np.ndarray, factor: float = 1.1) -> np.ndarray:
    return np.asarray(x, dtype=float) * factor


def _write_wav(path: str, x: np.ndarray, fs: int) -> None:
    data = np.clip(x, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(fs)
        f.writeframes(pcm.tobytes())


#: Delay introduced by the LAME encoder (576 + 529 samples).  The MP3 decoder
#: keeps it, therefore the attack has to remove it explicitly.
MP3_ENCODER_DELAY = 1105


def _read_wav(path: str) -> np.ndarray:
    import soundfile as sf

    data, _ = sf.read(path, dtype="float32", always_2d=False)
    return np.asarray(data, dtype=float)


def mp3_compress(x: np.ndarray, fs: int = 16000, bitrate: int = 128) -> np.ndarray:
    """MP3 compression at ``bitrate`` kbps.

    Uses ``lameenc`` for encoding and, for decoding, whichever backend is
    available (ffmpeg / soundfile with MPEG support / audioread).
    """
    x = np.asarray(x, dtype=float)
    tmpdir = tempfile.mkdtemp(prefix="wm_mp3_")
    try:
        wav_path = os.path.join(tmpdir, "in.wav")
        mp3_path = os.path.join(tmpdir, "out.mp3")
        _write_wav(wav_path, x, fs)

        encoded = None
        try:
            import lameenc

            enc = lameenc.Encoder()
            enc.set_bit_rate(bitrate)
            enc.set_in_sample_rate(fs)
            enc.set_channels(1)
            pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
            encoded = enc.encode(pcm.tobytes())
            encoded += enc.flush()
            with open(mp3_path, "wb") as f:
                f.write(encoded)
        except Exception:
            encoded = None

        if encoded is None:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError(
                    "no MP3 backend available (install 'lameenc' or ffmpeg)"
                )
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", wav_path,
                 "-b:a", f"{bitrate}k", mp3_path],
                check=True,
            )

        out = _decode_mp3(mp3_path, fs)
        # LAME delays the signal by 576 + 529 = 1105 samples and the decoder
        # does not remove it.  The delay is 3.45 watermark frames, so without
        # compensation the bit alignment is destroyed and every metric
        # (BER ~ 50 %, negative SNR) becomes meaningless.  Measured with
        # tests/diag_mp3_delay.py.
        out = out[MP3_ENCODER_DELAY:] if len(out) > MP3_ENCODER_DELAY else out
        n = len(x)
        return out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _decode_mp3(path: str, fs: int) -> np.ndarray:
    try:
        import soundfile as sf

        data, _ = sf.read(path, dtype="float32", always_2d=False)
        if data is not None and len(data) > 0:
            return np.asarray(data, dtype=float)
    except Exception:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = tf.name
        try:
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", path, tmp],
                check=True,
            )
            return _read_wav(tmp)
        finally:
            os.unlink(tmp)
    raise RuntimeError("cannot decode MP3 (need ffmpeg or libsndfile with MPEG support)")


# ---------------------------------------------------------------------------
# de-synchronisation CPOs
# ---------------------------------------------------------------------------
def jitter(x: np.ndarray, fs: int = 16000, delete_per_10: int = 1,
           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Delete ``delete_per_10`` randomly chosen samples out of every 10."""
    x = np.asarray(x, dtype=float)
    rng = rng or np.random.default_rng(0)
    n = len(x)
    n_blocks = n // 10
    keep = np.ones(n, dtype=bool)
    for b in range(n_blocks):
        start = b * 10
        k = min(delete_per_10, 10)
        idx = start + rng.choice(10, size=k, replace=False)
        keep[idx] = False
    return x[keep]


def _ola(x: np.ndarray, factor: float, frame_len: int = 1024, hop_out: int = 256) -> np.ndarray:
    """Overlap-add time stretching (pitch is changed as well)."""
    x = np.asarray(x, dtype=float)
    if abs(factor - 1.0) < 1e-9:
        return x.copy()
    win = np.hanning(frame_len)
    hop_in = int(round(hop_out * factor))
    n_frames = max(1, 1 + (len(x) - frame_len) // hop_in)
    out_len = n_frames * hop_out + frame_len
    out = np.zeros(out_len)
    wsum = np.zeros(out_len)
    for i in range(n_frames):
        s = i * hop_in
        seg = x[s : s + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        t = i * hop_out
        out[t : t + frame_len] += seg * win
        wsum[t : t + frame_len] += win**2
    out = np.divide(out, np.where(wsum > 1e-8, wsum, 1.0))
    target = int(len(x) * factor)
    return out[:target] if target < len(out) else np.pad(out, (0, target - len(out)))


def _wsola(x: np.ndarray, factor: float, frame_len: int = 1024, hop_out: int = 256,
           tol: int = 128) -> np.ndarray:
    """WSOLA time stretching: duration changes, pitch is preserved."""
    x = np.asarray(x, dtype=float)
    if abs(factor - 1.0) < 1e-9:
        return x.copy()
    win = np.hanning(frame_len)
    hop_in = int(round(hop_out * factor))
    n_frames = max(1, 1 + (len(x) - frame_len) // hop_in)
    out_len = n_frames * hop_out + frame_len
    out = np.zeros(out_len)
    wsum = np.zeros(out_len)
    prev_tail = None
    for i in range(n_frames):
        base = i * hop_in
        if prev_tail is not None:
            # search for the segment that best matches the previous tail
            lo = max(0, base - tol)
            hi = min(max(lo + 1, len(x) - frame_len), base + tol)
            if hi > lo:
                segs = np.lib.stride_tricks.sliding_window_view(x[lo:hi + frame_len], frame_len)
                mid = prev_tail[-tol:] if len(prev_tail) >= tol else prev_tail
                L = len(mid)
                if L > 0:
                    diffs = np.sum((segs[:, :L] - mid[None, :]) ** 2, axis=1)
                    base = lo + int(np.argmin(diffs))
        seg = x[base : base + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        t = i * hop_out
        out[t : t + frame_len] += seg * win
        wsum[t : t + frame_len] += win**2
        prev_tail = seg
    out = np.divide(out, np.where(wsum > 1e-8, wsum, 1.0))
    target = int(len(x) * factor)
    return out[:target] if target < len(out) else np.pad(out, (0, target - len(out)))


def time_scale(x: np.ndarray, fs: int = 16000, factor: float = 1.1) -> np.ndarray:
    """Time scaling without changing the pitch (WSOLA)."""
    return _wsola(np.asarray(x, dtype=float), factor)


def pitch_scale(x: np.ndarray, fs: int = 16000, factor: float = 1.1) -> np.ndarray:
    """Pitch scaling without changing the duration.

    Implemented as: resample by ``1/factor`` (changes pitch and duration),
    then stretch back to the original length with WSOLA (restores duration,
    keeps the new pitch).
    """
    x = np.asarray(x, dtype=float)
    if abs(factor - 1.0) < 1e-9:
        return x.copy()
    # resampling by 1/factor: pitch * factor, duration / factor
    new_len = int(len(x) / factor)
    resampled = _ola(x, 1.0 / factor)
    resampled = resampled[:new_len] if len(resampled) >= new_len else np.pad(
        resampled, (0, new_len - len(resampled))
    )
    stretched = _wsola(resampled, factor)
    n = len(x)
    return stretched[:n] if len(stretched) >= n else np.pad(stretched, (0, n - len(stretched)))


def wechat_like_recompress(x: np.ndarray, fs: int = 16000, bitrate: int = 64,
                           rounds: int = 2) -> np.ndarray:
    """Simulate a messaging-app round trip (MP3 re-encode, repeated).

    This is *our* extra evaluation scenario (not in the paper): it models the
    real-world case where a voice message is transcoded by the IM platform.
    """
    y = np.asarray(x, dtype=float)
    for _ in range(rounds):
        y = mp3_compress(y, fs=fs, bitrate=bitrate)
    return y


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
COMMON_ATTACKS: List[str] = [
    "RS",
    "RQ",
    "EA",
    "LF4",
    "LF6",
    "N30",
    "N20",
    "N10",
    "AS0.8",
    "AS0.9",
    "AS1.1",
    "AS1.2",
    "MP3128",
    "MP364",
]

DESYNC_ATTACKS: List[str] = [
    "J1/10",
    "J2/10",
    "TS0.8",
    "TS0.9",
    "TS1.1",
    "TS1.2",
    "PS0.8",
    "PS0.9",
    "PS1.1",
    "PS1.2",
]


def apply_attack(
    name: str,
    x: np.ndarray,
    fs: int = 16000,
    seed: int = 0,
    bitrate: int | None = None,
) -> np.ndarray:
    """Apply a named CPO to ``x``."""
    rng = np.random.default_rng(seed)
    if name == "RS":
        return resample_roundtrip(x, fs)
    if name == "RQ":
        return requantize(x, fs)
    if name == "EA":
        return echo_add(x, fs)
    if name == "LF4":
        return low_pass(x, fs, 4000)
    if name == "LF6":
        return low_pass(x, fs, 6000)
    if name.startswith("N") and name[1:].isdigit():
        return add_white_noise(x, fs, float(name[1:]), rng)
    if name.startswith("AS"):
        return amplitude_scale(x, float(name[2:]))
    if name.startswith("MP3"):
        # "MP3128" -> 128 kbps, "MP364" -> 64 kbps.
        # 码率数字紧跟在 "MP3" 之后，因此从索引 3 开始切；
        # 早前写成 name[4:] 会得到 28 / 4 kbps 这种不存在的低码率，
        # 导致 MP3 攻击的 BER 虚高到 ~50 %。
        br = bitrate if bitrate is not None else int(name[3:])
        return mp3_compress(x, fs, br)
    if name.startswith("J"):
        return jitter(x, fs, int(name[1]) if len(name) > 2 else 1, rng)
    if name.startswith("TS"):
        return time_scale(x, fs, float(name[2:]))
    if name.startswith("PS"):
        return pitch_scale(x, fs, float(name[2:]))
    raise ValueError(f"unknown attack {name!r}")
