"""Contract-testing stand-in. Selected only by ``A045_PIPELINE=stub``.

This exists so the HTTP layer (multipart parsing, validation, artefact shape,
clean-up, locking) can be tested without loading ~800 MB of checkpoints.  Its
numbers are **not** watermark measurements and must never be quoted as results:
every response it produces says so in ``report.pipeline_mode``, in the
``message`` prefix and in the ``X-Pipeline`` header.  ``backend/app.py`` refuses
to start a stub server on a non-loopback bind.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from . import settings as S


class StubPipeline:
    name = "stub"

    def __init__(self, threads: int = 1):
        self.threads = threads

    def startup(self) -> dict:
        return {"pipeline_mode": self.name,
                "note": "契约测试替身：未加载任何模型，分数与 SNR 均为占位常量。",
                "weights_sha256": {}, "model_versions": {"torch": "not-imported"},
                "seconds_to_load_models": 0.0}

    def run(self, method_id: str, x, params: dict, deadline: float) -> dict:
        from .errors import JobTimeout
        if time.time() > deadline:
            raise JobTimeout("stub")
        started = time.time()
        carrier = x.detach().cpu().numpy().reshape(-1).astype(np.float32)
        seed = int(hashlib.sha256(method_id.encode()).hexdigest()[:6], 16) / 0xFFFFFF
        gain = {"audio_seal": 0.9, "perth": 0.8, "parallel_ap": 0.95,
                "masknet_at_p": 0.97, "patfm": 0.6}[method_id]
        y = carrier * 0.999 + gain * 1e-4 * seed
        base = {"A": 0.07 + seed / 100, "A_original": 0.06 + seed / 100,
                "P": 0.35 + seed / 100, "P_rounded": 0.0, "A_window_count": 1,
                "P_return_shape": [], "P_min": 0.0, "P_max": 1.0}
        report = {
            "method": {"id": method_id, "title": S.METHOD_TITLES[method_id],
                       "selected_column": "stub"},
            "parameters_used": params,
            "scores": {"selected": base, "controls": {k: dict(base) for k in
                                                      ("clean", "A_only", "P_only", "Parallel")}},
            "deltas_vs_clean": {"A_minus_clean": 0.0, "P_minus_clean": 0.0,
                                "A_minus_parallel": 0.0, "P_minus_parallel": 0.0},
            "objective": {"snr_db": 20.0, "residual_power": 1e-8, "residual_rms": 1e-4,
                          "max_abs_residual": 2e-4, "output_peak_abs": float(np.abs(y).max()),
                          "clip_fraction": 0.0, "n_samples_clamped": 0,
                          "band_residual_energy": {}, "residual_power_A": 1e-8,
                          "residual_power_P": 1e-8},
            "masks": None,
            "timings_seconds": {"stub": round(time.time() - started, 4),
                                "total": round(time.time() - started, 4)},
            "memory_mb": {"rss_before_job": 0.0, "rss_after_job": 0.0,
                          "process_peak_since_start": 0.0},
        }
        return {"waveform": y.astype(np.float32), "sample_rate": S.SR, "report": report}
