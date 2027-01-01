from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.signal
import torch

import wavmark


_WAVMARK_MODEL: torch.nn.Module | None = None
_WAVMARK_DEVICE: torch.device | None = None


def _get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _get_model() -> torch.nn.Module:
    global _WAVMARK_MODEL, _WAVMARK_DEVICE
    if _WAVMARK_MODEL is None:
        _WAVMARK_DEVICE = _get_device()
        _WAVMARK_MODEL = wavmark.load_model().to(_WAVMARK_DEVICE)
        _WAVMARK_MODEL.eval()
    return _WAVMARK_MODEL


def _get_model_device() -> torch.device:
    _get_model()
    assert _WAVMARK_DEVICE is not None
    return _WAVMARK_DEVICE


def _to_mono_float32(x: np.ndarray) -> np.ndarray:

    a = np.asarray(x)
    if a.ndim == 1:
        y = a
    elif a.ndim == 2:

        if a.shape[0] >= a.shape[1]:
            y = np.mean(a, axis=1)
        else:
            y = np.mean(a, axis=0)
    else:
        raise ValueError(f"Unsupported audio shape: {a.shape}")

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return np.clip(y, -1.0, 1.0)


def _resample_to_16k(x: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    if int(sr) == 16000:
        return x.astype(np.float32, copy=False), 16000
    sr = int(sr)
    g = int(np.gcd(sr, 16000))
    up = 16000 // g
    down = sr // g
    y = scipy.signal.resample_poly(x, up, down).astype(np.float32)
    y = np.clip(y, -1.0, 1.0)
    return y, 16000


def _resample_from_16k(x16: np.ndarray, target_sr: int) -> Tuple[np.ndarray, int]:

    target_sr = int(target_sr)
    if target_sr == 16000:
        return x16.astype(np.float32, copy=False), 16000

    g = int(np.gcd(16000, target_sr))
    up = target_sr // g
    down = 16000 // g
    y = scipy.signal.resample_poly(np.asarray(x16, dtype=np.float32), up, down).astype(np.float32)
    y = np.clip(y, -1.0, 1.0)
    return y, target_sr


def _pad_or_trim(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == n:
        return x
    if x.size > n:
        return x[:n]
    out = np.zeros(n, dtype=np.float32)
    out[: x.size] = x
    return out


def _bits_str_to_01(bits_str: str) -> np.ndarray:
    bits_str = str(bits_str)
    if len(bits_str) != 32 or any(c not in "01" for c in bits_str):
        raise ValueError("bits_str must be a 32-length string of '0'/'1'")
    return np.asarray([1 if c == "1" else 0 for c in bits_str], dtype=np.int64)


def _bits_01_to_str(bits: np.ndarray) -> str:
    b = np.asarray(bits, dtype=np.int64).reshape(-1)
    if b.size != 32:
        raise ValueError(f"Expected 32 bits, got {b.size}")
    return "".join("1" if int(v) == 1 else "0" for v in b.tolist())


def _majority_vote(bits_list: List[np.ndarray]) -> np.ndarray:
    if not bits_list:
        return np.zeros(32, dtype=np.int64)
    M = np.stack([np.asarray(b, dtype=np.int64).reshape(32) for b in bits_list], axis=0)
    s = np.sum(M, axis=0)
    return (s >= (M.shape[0] / 2.0)).astype(np.int64)


@dataclass(frozen=True)
class WavmarkMeta:
    algo: str
    bits_len: int
    key: int
    sample_rate: int
    window_size: int
    hop_size: int
    n_windows: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algo": self.algo,
            "bits_len": int(self.bits_len),
            "key": int(self.key),
            "sample_rate": int(self.sample_rate),
            "window_size": int(self.window_size),
            "hop_size": int(self.hop_size),
            "n_windows": int(self.n_windows),
        }


def wavmark_embed_audio(
    audio: np.ndarray,
    sr: int,
    bits_str: str,
    *,
    key: int = 0,
    window_size: int = 16000,
    hop_size: int = 8000,
    max_windows: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    x = _to_mono_float32(audio)
    x16, _ = _resample_to_16k(x, int(sr))

    msg01 = _bits_str_to_01(bits_str).astype(np.float32)
    model = _get_model()
    device = _get_model_device()

    if x16.size < window_size:
        starts = [0]
    else:
        starts = list(range(0, x16.size - window_size + 1, hop_size))
        if max_windows and max_windows > 0:
            starts = starts[: int(max_windows)]

    y = x16.copy()
    n_done = 0

    with torch.no_grad():
        for s in starts:
            chunk = _pad_or_trim(y[s : s + window_size], window_size)

            sig_t = torch.from_numpy(chunk).to(device=device, dtype=torch.float32)[None, :]
            msg_t = torch.from_numpy(msg01).to(device=device, dtype=torch.float32)[None, :]


            wmd_t = model.encode(sig_t, msg_t)
            wmd = wmd_t.detach().cpu().numpy().reshape(-1).astype(np.float32)


            end = min(s + window_size, y.size)
            y[s:end] = wmd[: end - s]
            n_done += 1

    y = np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)

    meta = WavmarkMeta(
        algo="WAVMARK_32_POSTHOC",
        bits_len=32,
        key=int(key),
        sample_rate=16000,
        window_size=int(window_size),
        hop_size=int(hop_size),
        n_windows=int(n_done),
    ).to_dict()
    meta["bits_str"] = str(bits_str)

    return y, meta


def wavmark_decode_audio(
    audio: np.ndarray,
    sr: int,
    meta: Dict[str, Any],
) -> Tuple[str, List[float]]:

    x = _to_mono_float32(audio)
    x16, _ = _resample_to_16k(x, int(sr))

    bits_len = int(meta.get("bits_len", 32))
    if bits_len != 32:
        raise ValueError(f"Expected bits_len=32, got {bits_len}")

    window_size = int(meta.get("window_size", 16000))
    hop_size = int(meta.get("hop_size", 8000))

    max_windows = int(meta.get("n_windows", 0))

    model = _get_model()
    device = _get_model_device()

    if x16.size < window_size:
        starts = [0]
    else:
        starts = list(range(0, x16.size - window_size + 1, hop_size))
        if max_windows and max_windows > 0:
            starts = starts[: int(max_windows)]

    decoded_list: List[np.ndarray] = []

    with torch.no_grad():
        for s in starts:
            chunk = _pad_or_trim(x16[s : s + window_size], window_size)
            sig_t = torch.from_numpy(chunk).to(device=device, dtype=torch.float32)[None, :]
            prob = model.decode(sig_t)
            bits01 = (prob >= 0.5).int().detach().cpu().numpy().reshape(-1).astype(np.int64)
            decoded_list.append(bits01)

    bits_hat_arr = _majority_vote(decoded_list)
    bits_hat = _bits_01_to_str(bits_hat_arr)


    if decoded_list:
        M = np.stack(decoded_list, axis=0)
        final = bits_hat_arr.reshape(1, 32)
        agree = np.mean(M == final, axis=0)
        scores = agree.astype(float).tolist()
    else:
        scores = [0.0] * 32

    return bits_hat, scores
