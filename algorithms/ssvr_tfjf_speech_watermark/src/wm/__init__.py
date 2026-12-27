"""SSVR / TFJF robust speech watermarking — reproduction package.

Reference
    F. Xu, J. Li, X. Xu, "A Robust Watermarking Method for Speech Legitimacy
    Authentication Based on SSVR and TFJF", Circuits, Systems, and Signal
    Processing, 45:1374-1401 (2026). doi:10.1007/s00034-025-03292-6
"""

from .dtcwt import DTCWT, DTCWTError
from .features import (
    WatermarkConfig,
    compute_energy,
    compute_ssvr,
    compute_tfjf,
    frame_signal,
    select_embedding_frames,
    split_frame,
    weighted_energy,
)
from .metrics import ber, payload_capacity_bps, pesq, snr_db
from .watermark import EmbedResult, embed_watermark, extract_watermark

__version__ = "1.0.0"

__all__ = [
    "DTCWT",
    "DTCWTError",
    "WatermarkConfig",
    "EmbedResult",
    "embed_watermark",
    "extract_watermark",
    "compute_tfjf",
    "compute_ssvr",
    "compute_energy",
    "weighted_energy",
    "select_embedding_frames",
    "split_frame",
    "frame_signal",
    "snr_db",
    "ber",
    "pesq",
    "payload_capacity_bps",
]
