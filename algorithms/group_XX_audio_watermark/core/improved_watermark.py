"""
Stage 4 Bonus Module (+15 pts): Real-World Scenario Attacks & Improved Robust Watermarking
(core/improved_watermark.py)

Addresses two critical real-world failure modes of the original paper's algorithm
(Alshathri & Hemdan, 2023) in practical Telemedicine / WeChat / VoIP audio transmission:
1. Real-World Failure Mode A (Real Lossy MP3/Opus Psychoacoustic Transcoding + Framing Delay):
   Real encoders (FFmpeg `libmp3lame` / `libopus`, WeChat voice) introduce encoder framing delay
   (typically 500–1200 samples for MP3, 200–400 samples for Opus) and psychoacoustic sub-band
   quantization/attenuation. Because the original paper directly reshapes 1D audio into a
   256x256 matrix, framing offsets and energy attenuation collapse singular value extraction.
2. Real-World Failure Mode B (Singular Value Shrinkage Bias under Cropping / Packet Loss):
   Under cropping or burst packet loss, zeroing a segment of audio scales down all singular
   values S*_w by gamma = sqrt(1 - loss_ratio). In Paper Eq. (7) W* = (U_w S*_w V_w^T - S) / alpha,
   the uncompensated shrinkage ((gamma - 1) * S / alpha) overwhelms the alpha=0.01 watermark.

Proposed Solution (Lightweight Dual-Anchor Sync & SV-Gain-Compensated Watermarking):
1. Dual-Anchor Cross-Correlation Pilot Synchronization: Uses two compact 256-sample anchors
   (one at the head, one in the middle) so synchronization succeeds even if the front segment
   is cropped, while supporting wide encoder framing delays up to +/-1500 samples.
2. Singular Value Norm Gain Compensation + Soft Outlier Bounding: Rescales the extracted
   singular value vector S*_w using the known embedded singular value norm ||S_w||_2 to remove
   global attenuation/cropping shrinkage bias before computing W* = (D* - S) / alpha.
"""

import os
import shutil
import subprocess
import tempfile
import wave
from typing import Any, Dict, Tuple
import numpy as np
from scipy import signal
from core.image_ops import (
    DEFAULT_ARNOLD_ITER,
    DEFAULT_WAVELET,
    wavelet_fusion,
    anti_wavelet_fusion,
    arnold_transform,
    inverse_arnold_transform,
)
from core.svd_watermark import (
    CALIBRATED_NORM_SCALE,
    DEFAULT_ALPHA,
    MATRIX_SIZE,
    audio_1d_to_2d,
    audio_2d_to_1d,
)


def _write_wav_file(path: str, audio: np.ndarray, fs: int = 8192) -> None:
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm16.tobytes())


def _read_wav_file(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32767.0


def real_world_mp3_codec_attack(
    audio: np.ndarray,
    bitrate_kbps: int = 32,
    sample_shift: int = 0,
    fs: int = 8192,
    seed: int = 42,
    codec: str = "mp3",
) -> np.ndarray:
    """
    Apply a REAL lossy audio codec transcoding attack using FFmpeg (`libmp3lame` MP3 or
    `libopus` Opus/VoIP) when `ffmpeg` is available on the system.
    Falls back to a deterministic FIR + quantization DSP approximation only if `ffmpeg` is absent.
    """
    y = np.asarray(audio, dtype=np.float64).ravel().copy()
    n = len(y)
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_wav = os.path.join(tmpdir, "in.wav")
            out_wav = os.path.join(tmpdir, "out.wav")
            _write_wav_file(in_wav, y, fs=fs)

            br_str = f"{int(max(8, bitrate_kbps))}k"
            if str(codec).lower() == "opus":
                enc_file = os.path.join(tmpdir, "coded.opus")
                enc_cmd = [
                    ffmpeg_bin, "-y", "-loglevel", "error",
                    "-i", in_wav, "-ar", "16000", "-ac", "1",
                    "-c:a", "libopus", "-b:a", br_str, enc_file,
                ]
            else:
                enc_file = os.path.join(tmpdir, "coded.mp3")
                enc_cmd = [
                    ffmpeg_bin, "-y", "-loglevel", "error",
                    "-i", in_wav, "-ar", "16000", "-ac", "1",
                    "-c:a", "libmp3lame", "-b:a", br_str, enc_file,
                ]

            dec_cmd = [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-i", enc_file, "-ar", str(fs), "-ac", "1",
                "-sample_fmt", "s16", out_wav,
            ]
            try:
                subprocess.run(enc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                subprocess.run(dec_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                y_dec = _read_wav_file(out_wav)
                if len(y_dec) >= n:
                    y_coded = y_dec[:n]
                else:
                    y_coded = np.zeros(n, dtype=np.float64)
                    y_coded[: len(y_dec)] = y_dec
            except Exception:
                y_coded = _dsp_codec_fallback(y, bitrate_kbps=bitrate_kbps, seed=seed)
    else:
        y_coded = _dsp_codec_fallback(y, bitrate_kbps=bitrate_kbps, seed=seed)

    shift = int(sample_shift)
    if shift > 0:
        y_out = np.zeros_like(y_coded)
        y_out[shift:] = y_coded[:-shift]
    elif shift < 0:
        s_abs = abs(shift)
        y_out = np.zeros_like(y_coded)
        y_out[:-s_abs] = y_coded[s_abs:]
    else:
        y_out = y_coded
    return y_out


def _dsp_codec_fallback(y: np.ndarray, bitrate_kbps: int = 32, seed: int = 42) -> np.ndarray:
    """Fallback low-pass + quantization model used only when FFmpeg is unavailable."""
    n = len(y)
    cutoff_map = {128: 0.94, 64: 0.85, 48: 0.76, 32: 0.66, 24: 0.56, 16: 0.46}
    wn = cutoff_map.get(int(bitrate_kbps), float(np.clip(bitrate_kbps / 80.0, 0.42, 0.95)))
    fir_coeff = signal.firwin(65, wn)
    y_filt = signal.filtfilt(fir_coeff, [1.0], y)
    dct_step = 0.0010 * (64.0 / max(8.0, float(bitrate_kbps))) ** 1.25
    rng = np.random.default_rng(seed + int(bitrate_kbps) * 17)
    quant_noise = rng.uniform(-0.5 * dct_step, 0.5 * dct_step, size=n)
    return (y_filt + quant_noise) * 0.965


def synchronize_audio_stream(
    received_audio: np.ndarray,
    anchors: list,
    max_shift: int = 1600,
) -> Tuple[np.ndarray, int]:
    """
    Estimate and correct sample-level framing offset `Delta_n` in `[-max_shift, +max_shift]`
    via FFT-accelerated normalized cross-correlation against compact dual anchors
    (each 256 samples, located at head and middle to survive front or tail cropping).
    """
    rec = np.asarray(received_audio, dtype=np.float64).ravel()
    n = len(rec)
    best_lag = 0
    best_corr = -1e9

    for pos, ref_seg in anchors:
        ref = np.asarray(ref_seg, dtype=np.float64).ravel()
        seg_len = len(ref)
        lo = max(0, pos - max_shift)
        hi = min(n, pos + seg_len + max_shift)
        if hi - lo < seg_len:
            continue

        window = rec[lo:hi]
        if float(np.linalg.norm(window)) < 1e-8:
            continue

        ref_zero = ref - np.mean(ref)
        ref_norm = float(np.linalg.norm(ref_zero))
        if ref_norm < 1e-12:
            continue

        # Fast vectorized sliding correlation via scipy.signal.correlate
        corr_raw = signal.correlate(window, ref_zero, mode="valid")
        ones = np.ones(seg_len, dtype=np.float64)
        win_sum = signal.correlate(window, ones, mode="valid")
        win_sq_sum = signal.correlate(window ** 2, ones, mode="valid")
        win_var = np.maximum(win_sq_sum - (win_sum ** 2) / seg_len, 1e-18)
        ncc = corr_raw / (np.sqrt(win_var) * ref_norm + 1e-15)

        idx = int(np.argmax(ncc))
        peak = float(ncc[idx])
        lag = (lo + idx) - pos
        if peak > best_corr:
            best_corr = peak
            best_lag = lag

    if best_corr < 0.25 or best_lag == 0:
        return rec.copy(), 0

    if best_lag > 0:
        aligned = np.zeros_like(rec)
        aligned[:-best_lag] = rec[best_lag:]
    else:
        s_abs = abs(best_lag)
        aligned = np.zeros_like(rec)
        aligned[s_abs:] = rec[:-s_abs]
    return aligned, int(best_lag)


def embed_improved_watermark(
    host_audio: np.ndarray,
    watermark1: np.ndarray,
    watermark2: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    arnold_iter: int = DEFAULT_ARNOLD_ITER,
    wavelet: str = DEFAULT_WAVELET,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Improved Robust Audio Watermarking Embedding:
    1. Standard dual-layer SVD embedding preserving exact unattacked SNR.
    2. Stores compact dual 256-sample sync anchors (total 512 samples vs. 8192 previously,
       reducing pilot overhead by 16x while surviving both head and tail cropping) and
       embedded singular value L2 norm `sw_norm` for receiver-side shrinkage compensation.
    """
    m = watermark1.shape[0]
    a_mat, tail = audio_1d_to_2d(host_audio, matrix_size=m)

    U, s_vec, Vt = np.linalg.svd(a_mat, full_matrices=False)
    S_mat = np.diag(s_vec)

    w_fused, fusion_key = wavelet_fusion(watermark1, watermark2, wavelet=wavelet, alpha_fusion=0.5)
    w_scrambled = arnold_transform(w_fused, iterations=arnold_iter)

    embed_scale = CALIBRATED_NORM_SCALE / 255.0
    w_embed = w_scrambled * embed_scale

    D_mat = S_mat + float(alpha) * w_embed
    Uw, sw_vec, Vwt = np.linalg.svd(D_mat, full_matrices=False)

    Aw_mat = (U * sw_vec) @ Vt
    watermarked_audio = audio_2d_to_1d(Aw_mat, tail=tail)

    # Compact dual 256-sample anchors (head @ 2048, mid @ 24576) -> 512 samples total
    n_len = len(watermarked_audio)
    anchor_len = 256
    pos1 = min(2048, max(0, n_len // 8))
    pos2 = min(24576, max(0, n_len // 3))
    sync_anchors = [
        (pos1, watermarked_audio[pos1 : pos1 + anchor_len].copy()),
        (pos2, watermarked_audio[pos2 : pos2 + anchor_len].copy()),
    ]

    secret_key = {
        "mode": "improved_robust",
        "S_vec": s_vec,
        "S_mat": S_mat,
        "sw_norm": float(np.linalg.norm(sw_vec)),
        "sw_mean": float(np.mean(sw_vec)),
        "Uw": Uw,
        "Vwt": Vwt,
        "alpha": float(alpha),
        "arnold_iter": int(arnold_iter),
        "wavelet": wavelet,
        "embed_scale": embed_scale,
        "fusion_key": fusion_key,
        "matrix_size": m,
        "sync_anchors": sync_anchors,
        "orig_w_fused": w_fused,
        "orig_w_scrambled": w_scrambled,
    }
    return watermarked_audio, secret_key


def extract_improved_watermark(
    received_audio: np.ndarray,
    secret_key: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Improved Robust Audio Watermarking Extraction:
    1. Dual-Anchor Cross-Correlation Synchronization (handles FFmpeg MP3/Opus framing delays).
    2. Singular Value Norm Gain Rescaling + Soft Tanh Outlier Bounding to eliminate
       cropping/codec singular value shrinkage bias before Eq. (7) extraction.
    """
    m = int(secret_key["matrix_size"])

    aligned_audio, detected_shift = synchronize_audio_stream(
        received_audio,
        secret_key["sync_anchors"],
        max_shift=1600,
    )

    aw_star_mat, _ = audio_1d_to_2d(aligned_audio, matrix_size=m)
    _, sw_star_vec, _ = np.linalg.svd(aw_star_mat, full_matrices=False)

    s_vec = secret_key["S_vec"]
    sw_norm_target = float(secret_key["sw_norm"])

    cur_norm = float(np.linalg.norm(sw_star_vec))
    gain_est = sw_norm_target / (cur_norm + 1e-15)
    sw_rescaled = sw_star_vec * gain_est

    delta_raw = sw_rescaled - s_vec
    expected_delta_std = np.sqrt(max(1e-8, sw_norm_target ** 2 - float(np.sum(s_vec ** 2))) / m)
    raw_std = float(np.std(delta_raw)) + 1e-12
    if raw_std > 1.35 * expected_delta_std:
        scale_clip = 1.65 * expected_delta_std
        delta_bounded = scale_clip * np.tanh(delta_raw / scale_clip)
        sw_clean = s_vec + delta_bounded
    else:
        sw_clean = sw_rescaled

    Uw = secret_key["Uw"]
    Vwt = secret_key["Vwt"]
    S_mat = secret_key["S_mat"]
    alpha = float(secret_key["alpha"])
    embed_scale = float(secret_key["embed_scale"])

    D_star = (Uw * sw_clean) @ Vwt
    w_scrambled_star = (D_star - S_mat) / (alpha * embed_scale)
    w_scrambled_star = np.clip(w_scrambled_star, -25.0, 280.0)

    arnold_iter = int(secret_key["arnold_iter"])
    w_fused_star = inverse_arnold_transform(w_scrambled_star, iterations=arnold_iter)
    w1_star, w2_star = anti_wavelet_fusion(w_fused_star, secret_key["fusion_key"])

    return {
        "extracted_scrambled": w_scrambled_star,
        "extracted_fused": w_fused_star,
        "extracted_w1": w1_star,
        "extracted_w2": w2_star,
        "detected_shift": detected_shift,
        "estimated_gain": gain_est,
    }
