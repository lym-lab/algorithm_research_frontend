import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


SERVICE_DIR = Path(__file__).resolve().parent.parent
A095_ROOT = Path(os.environ.get("A095_ROOT", SERVICE_DIR.parents[1])).resolve()
REPO_DIR = Path(
    os.environ.get("A095_REPO_DIR", A095_ROOT / "voice-anon-simple" / "Projected CFG Anonymization")
).resolve()
# Do not call .resolve() here: it follows the venv symlinks to /usr/bin/python3
# and breaks both PATH priority and the metrics interpreter.
VENV_PYTHON = Path(os.environ.get("A095_VENV_PYTHON", A095_ROOT / ".venv" / "bin" / "python")).absolute()
METRICS_SCRIPT = Path(
    os.environ.get("A095_METRICS_SCRIPT", A095_ROOT / "work" / "scripts" / "eval_speaker.py")
).resolve()
AR_REFERENCE = Path(
    os.environ.get("A095_AR_REFERENCE", SERVICE_DIR / "assets" / "ar_reference_female_4s.wav")
).resolve()

DATA_DIR = Path(os.environ.get("A095_DATA_DIR", SERVICE_DIR.parent / "data")).resolve()
JOB_DIR = DATA_DIR / "jobs"
RESULT_DIR = DATA_DIR / "results"
TMP_DIR = DATA_DIR / "tmp"

METHOD_ID = os.environ.get("A095_METHOD_ID", "a095_voice_anonymization")
MAX_UPLOAD_MB = _env_int("A095_MAX_UPLOAD_MB", 10)
MAX_INPUT_SEC = _env_float("A095_MAX_INPUT_SEC", 5.0)
MIN_INPUT_SEC = _env_float("A095_MIN_INPUT_SEC", 0.8)
MAX_OUTPUT_SEC = _env_float("A095_MAX_OUTPUT_SEC", 60.0)
MAX_QUEUE = _env_int("A095_MAX_QUEUE", 1)
WORKERS = _env_int("A095_WORKERS", 1)
JOB_TIMEOUT_SEC = _env_int("A095_JOB_TIMEOUT_SEC", 1200)
REQUEST_TIMEOUT_SEC = _env_int("A095_REQUEST_TIMEOUT_SEC", 1500)
METRICS_TIMEOUT_SEC = _env_int("A095_METRICS_TIMEOUT_SEC", 180)
RETAIN_HOURS = _env_int("A095_RETAIN_HOURS", 24)
THREADS = _env_int("A095_THREADS", 2)
PUBLIC_BASE_URL = os.environ.get("A095_PUBLIC_BASE_URL", "").rstrip("/")
CORS_ORIGINS = [
    item.strip()
    for item in os.environ.get("A095_CORS_ORIGINS", "*").split(",")
    if item.strip()
]


def ensure_dirs() -> None:
    for path in (JOB_DIR, RESULT_DIR, TMP_DIR):
        path.mkdir(parents=True, exist_ok=True)


def check_environment() -> list[str]:
    problems = []
    for path, label in (
        (REPO_DIR / "run.sh", "A095 run.sh"),
        (REPO_DIR / "configs" / "v2" / "vc_wrapper.yaml", "A095 model config"),
        (AR_REFERENCE, "AR reference audio"),
        (VENV_PYTHON, "A095 venv python"),
        (METRICS_SCRIPT, "CAM++ metrics script"),
    ):
        if not path.exists():
            problems.append(f"{label} not found: {path}")
    return problems