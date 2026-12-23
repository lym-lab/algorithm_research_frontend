"""Service limits for the A045 watermark backend.

Every number here is a project choice, not a paper or upstream value.  The
limits exist because the service is CPU-only and runs one model job at a time:
bounded input length, bounded artefact lifetime.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Archive layout keeps history-cebe3e6 inside the package; the original
# workspace had it beside the project root.
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"

SR = 16000
DEFAULT_MESSAGE = "1010000001000101"  # 0xA045, self-chosen; the paper fixes no message

MAX_UPLOAD_MB = float(os.environ.get("A045_MAX_UPLOAD_MB", "25"))
MAX_SECONDS = float(os.environ.get("A045_MAX_SECONDS", "20"))
MIN_SECONDS = float(os.environ.get("A045_MIN_SECONDS", "0.5"))
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000

# A job holds the only model slot; a second request waits this long, then gets 503.
QUEUE_WAIT_S = float(os.environ.get("A045_QUEUE_WAIT_S", "10"))
# Cooperative deadline: checked at stage boundaries, it cannot preempt a running
# forward pass, and this is stated in the method description.
JOB_TIMEOUT_S = float(os.environ.get("A045_JOB_TIMEOUT_S", "180"))

ARTEFACT_DIR = Path(os.environ.get("A045_ARTEFACT_DIR", str(REPO / "outputs" / "web")))
ARTEFACT_TTL_S = float(os.environ.get("A045_ARTEFACT_TTL_S", "3600"))
ARTEFACT_MAX_TASKS = int(os.environ.get("A045_ARTEFACT_MAX_TASKS", "200"))
SWEEP_INTERVAL_S = 300.0

TORCH_THREADS = int(os.environ.get("A045_TORCH_THREADS", "2"))

# Absolute override for artefact URLs; empty means derive from the request.
PUBLIC_BASE_URL = os.environ.get("A045_PUBLIC_BASE_URL", "").rstrip("/")

# 5173 = vite dev, 4173 = vite preview; both are loopback-only demo origins.
CORS_ORIGINS = [o for o in os.environ.get(
    "A045_CORS_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173,"
    "http://127.0.0.1:4173,http://localhost:4173").split(",") if o]

METHOD_IDS = (
    "audio_seal",
    "perth",
    "parallel_ap",
    "masknet_at_p",
    "patfm",
)

METHOD_TITLES = {
    "audio_seal": "AudioSeal 单路水印（适配权重 A_T）",
    "perth": "PerTh 单路水印",
    "parallel_ap": "Parallel A+P 直接叠加（论文 Eq. 1）",
    "masknet_at_p": "历史 MaskNet 自适应路由（论文 Eq. 5 实现，历史权重）",
    "patfm": "PA-TFM 时频复用（本项目实现，自设常数）",
}
