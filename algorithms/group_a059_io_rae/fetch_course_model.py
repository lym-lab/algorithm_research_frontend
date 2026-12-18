"""Download the model pinned by the course implementation."""
from hashlib import file_digest
from pathlib import Path

from faster_whisper.utils import download_model
from evaluate_asr import MODEL_REVISION, MODEL_SHA256


if __name__ == "__main__":
    cache = Path(__file__).resolve().parent / ".asr-cache"
    directory = Path(download_model("tiny.en", revision=MODEL_REVISION, cache_dir=str(cache)))
    with (directory / "model.bin").open("rb") as model_file:
        if file_digest(model_file, "sha256").hexdigest() != MODEL_SHA256:
            raise SystemExit("Whisper model SHA-256 differs from the project pin.")
    print(directory)
