"""Optional wideband PESQ for original and saved watermarked audio."""

import numpy as np
from scipy.signal import resample_poly

from watermark.baseline import SAMPLE_RATE


class WidebandPESQ:
    def __init__(self, enabled):
        self.enabled = enabled
        self.score = None
        self.unavailable = ""
        if enabled:
            try:
                from pesq import pesq
            except (ImportError, OSError) as exc:
                self.unavailable = f"{type(exc).__name__}: {exc}"
            else:
                self.score = pesq

    def compare(self, reference, degraded):
        if not self.enabled:
            return "not_requested", "", ""
        if self.score is None:
            return "unavailable", "", self.unavailable
        try:
            if reference.shape != degraded.shape:
                raise ValueError("PESQ 输入需为等长的已对齐波形。")
            if len(reference) < SAMPLE_RATE // 4:
                raise ValueError("PESQ 输入至少需要 0.25 秒音频。")
            ref = resample_poly(reference, 2, 3).astype(np.float32)
            deg = resample_poly(degraded, 2, 3).astype(np.float32)
            value = float(self.score(16_000, ref, deg, "wb"))
            if not np.isfinite(value) or value < -0.5 or value > 4.7:
                raise ValueError(f"PESQ 库返回无效分数 {value}。")
        except Exception as exc:
            return "error", "", f"{type(exc).__name__}: {exc}"
        return "ok", round(value, 4), ""
