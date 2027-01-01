from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np

def _to_2d_mel(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m)
    if m.ndim == 3:
        if m.shape[0] != 1:
            raise ValueError(f"Expected mel shape [1,C,T] or [C,T], got {m.shape}")
        m = m[0]
    if m.ndim != 2:
        raise ValueError(f"Expected mel ndim=2 (or 3 with batch=1), got {m.ndim}, shape={m.shape}")
    return m.astype(np.float32, copy=False)


def _align_mels(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a2 = _to_2d_mel(a)
    b2 = _to_2d_mel(b)
    C = min(a2.shape[0], b2.shape[0])
    T = min(a2.shape[1], b2.shape[1])
    return a2[:C, :T], b2[:C, :T]


def _rand_bits_str(n_bits: int, rng: np.random.Generator) -> str:
    return "".join("1" if x else "0" for x in rng.integers(0, 2, size=n_bits).tolist())


def _bit_accuracy(gt: str, pred: str) -> float:
    L = min(len(gt), len(pred))
    if len(gt) == 0:
        return 0.0
    correct = sum(1 for i in range(L) if gt[i] == pred[i])
    return correct / len(gt)


def _generate_prc_sequence(length: int, seed: int) -> np.ndarray:

    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=length, dtype=np.int64)
    seq = 2.0 * bits - 1.0
    return seq.astype(np.float32)


def _compute_energy_mask_from_clean_roi(clean_roi: np.ndarray) -> np.ndarray:

    x = np.asarray(clean_roi, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected clean_roi shape [C,T], got {x.shape}")


    e = np.mean(x, axis=0)


    p10 = float(np.percentile(e, 10))
    p90 = float(np.percentile(e, 90))
    denom = (p90 - p10) if (p90 > p10) else 1.0

    u = (e - p10) / denom
    u = np.clip(u, 0.0, 1.0)


    mask_t = 0.5 + u
    return mask_t.reshape(1, -1).astype(np.float32)


@dataclass(frozen=True)
class MelShieldMeta:
    algo: str
    bits_len: int
    key: int
    freq_range: Tuple[int, int]
    mel_shape: Tuple[int, int]
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algo": self.algo,
            "bits_len": int(self.bits_len),
            "key": int(self.key),
            "freq_range": (int(self.freq_range[0]), int(self.freq_range[1])),
            "mel_shape": (int(self.mel_shape[0]), int(self.mel_shape[1])),
            "alpha": float(self.alpha),
        }


def mel_shield_embed(
    mel_clean: np.ndarray,
    bits_str: str,
    *,
    alpha: float = 0.005,
    key: int = 1234,
    freq_range: Tuple[int, int] = (20, 55),
) -> Tuple[np.ndarray, Dict[str, Any]]:

    mel2 = _to_2d_mel(mel_clean)
    C, T = mel2.shape

    bits = str(bits_str)
    if any(ch not in "01" for ch in bits):
        raise ValueError("bits_str must be a string of '0'/'1'")

    bits_len = len(bits)
    if bits_len <= 0:
        raise ValueError("bits_str is empty; bits_len must be > 0")

    f_start, f_end = freq_range
    f_start = max(0, min(int(f_start), C))
    f_end = max(f_start + 1, min(int(f_end), C))
    valid_C = f_end - f_start


    clean_roi = mel2[f_start:f_end, :]
    mask_t = _compute_energy_mask_from_clean_roi(clean_roi)
    mask = np.broadcast_to(mask_t, (valid_C, T)).astype(np.float32, copy=False)


    watermark_layer = np.zeros((valid_C, T), dtype=np.float32)
    for i, b in enumerate(bits):
        sign = 1.0 if b == "1" else -1.0
        seq = _generate_prc_sequence(valid_C * T, seed=(key + i * 100)).reshape(valid_C, T)
        watermark_layer += sign * seq


    watermark_layer /= float(np.sqrt(bits_len))


    margin = 0.02
    mel_safe = np.clip(mel2, margin, 1.0 - margin)


    mel_wm = mel_safe.copy()
    mel_wm[f_start:f_end, :] += (watermark_layer * mask) * float(alpha)
    mel_wm = np.clip(mel_wm, 0.0, 1.0).astype(np.float32, copy=False)

    meta = MelShieldMeta(
        algo="PRC_CORR",
        bits_len=bits_len,
        key=key,
        freq_range=(f_start, f_end),
        mel_shape=(C, T),
        alpha=float(alpha),
    ).to_dict()
    meta["bits_str"] = bits

    return mel_wm, meta


def mel_shield_decode(
    mel_det: np.ndarray,
    mel_clean: np.ndarray,
    meta: Dict[str, Any],
) -> Tuple[str, List[float]]:

    det2, clean2 = _align_mels(mel_det, mel_clean)

    key = int(meta.get("key", 1234))

    if "bits_len" in meta:
        bits_len = int(meta["bits_len"])
    elif "bits_str" in meta:
        bits_len = len(str(meta["bits_str"]))
    else:
        raise KeyError("meta missing bits_len/bits_str")

    freq_start, freq_end = meta.get("freq_range", (0, det2.shape[0]))
    freq_start = int(freq_start)
    freq_end = int(freq_end)

    mel_shape = meta.get("mel_shape", det2.shape)
    if isinstance(mel_shape, (list, tuple)) and len(mel_shape) >= 2:
        orig_C, orig_T = int(mel_shape[0]), int(mel_shape[1])
    else:
        orig_C, orig_T = det2.shape[0], det2.shape[1]


    residual = (det2 - clean2).astype(np.float32, copy=False)
    residual -= float(np.mean(residual))


    C_now = residual.shape[0]
    freq_start = max(0, min(freq_start, C_now))
    freq_end = max(freq_start + 1, min(freq_end, C_now))
    valid_C = freq_end - freq_start


    T_use = min(residual.shape[1], orig_T)
    roi = residual[freq_start:freq_end, :T_use]
    current_T = roi.shape[1]


    clean_roi = clean2[freq_start:freq_end, :T_use]
    mask_t = _compute_energy_mask_from_clean_roi(clean_roi)
    mask = np.broadcast_to(mask_t, (valid_C, current_T)).astype(np.float32, copy=False)

    bits_hat: List[str] = []
    scores: List[float] = []

    for i in range(bits_len):

        seq_full = _generate_prc_sequence(valid_C * orig_T, seed=(key + i * 100)).reshape(valid_C, orig_T)
        seq = seq_full[:, :current_T]

        score = float(np.sum(roi * (mask * seq)))
        if score >= 0.0:
            bits_hat.append("1")
        else:
            bits_hat.append("0")
        scores.append(abs(score))

    return "".join(bits_hat), scores
