"""Path and environment resolution for the A095 experiment harness."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


CORE_REPO = _env_path(
    "A095_CORE_REPO",
    PROJECT_ROOT / "voice-anon-simple" / "Projected CFG Anonymization",
)
WORK_DIR = _env_path("A095_WORK_DIR", PROJECT_ROOT / "work" / "experiments")

DOWNLOADS_DIR = WORK_DIR / "downloads"
METADATA_DIR = WORK_DIR / "metadata"
MODELS_DIR = WORK_DIR / "models"
DATA_DIR = WORK_DIR / "data"
FORMAL_DATA_DIR = WORK_DIR / "data_formal"
RESULTS_DIR = WORK_DIR / "results"

PARQUET_PATH = _env_path(
    "A095_LIBRISPEECH_PARQUET",
    DOWNLOADS_DIR / "librispeech-validation-clean.parquet",
)
SPEAKERS_TXT = _env_path("A095_SPEAKERS_TXT", METADATA_DIR / "SPEAKERS.TXT")
WHISPER_DIR = _env_path("A095_WHISPER_DIR", MODELS_DIR / "whisper-small.en")
ECAPA_DIR = _env_path("A095_ECAPA_DIR", MODELS_DIR / "ecapa-voxceleb")

CAMPPUS_CHECKPOINT = CORE_REPO / "pretrained" / "campplus" / "campplus_cn_common.bin"


def ensure_work_dirs() -> None:
    for path in (DOWNLOADS_DIR, METADATA_DIR, MODELS_DIR, DATA_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
