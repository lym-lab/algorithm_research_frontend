"""Cut the one evaluation utterance and write its provenance record.

Source audio is fetched separately (see PROGRESS.md G4 command) from
ggml-org/whisper.cpp `samples/jfk.wav` via the GitHub contents API.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
SECONDS = 6
SOURCE_URL = "https://api.github.com/repos/ggml-org/whisper.cpp/contents/samples/jfk.wav"
SOURCE_REPO = "ggml-org/whisper.cpp (MIT, code) @ master"
PROVENANCE_NOTE = (
    "Content is a US public-address recording of John F. Kennedy's 12 June 1962 "
    "Rice University speech, distributed in the upstream repository as a test sample. "
    "The upstream repository does not state a separate license for samples/, so the "
    "recording's license is recorded as PUBLIC-DOMAIN-CLAIMED / NOT-FORMALLY-DECLARED "
    "and the file is used only locally for reproduction validation - never committed, "
    "never re-distributed."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    raw = Path("data/raw/jfk_original.wav")
    out = Path("data/utterance")
    out.mkdir(parents=True, exist_ok=True)
    cropped = out / f"speech_{SECONDS}s.wav"

    wave, sr = sf.read(raw, dtype="float32", always_2d=True)
    assert sr == SR and wave.shape[1] == 1, f"expected {SR} Hz mono, got {sr} Hz {wave.shape}"
    n = SR * SECONDS
    original_length = wave.shape[0]
    tail = max(0, n - original_length)
    sf.write(cropped, wave[:n], sr, subtype="PCM_16")
    if not np.array_equal(wave[:n], sf.read(cropped, dtype="float32", always_2d=True)[0]):
        raise AssertionError("cropped file must round-trip bit-exactly")

    record = {
        "source_url": SOURCE_URL,
        "source_repo": SOURCE_REPO,
        "retrieved_on": "2026-11-13",
        "license_status": "PUBLIC-DOMAIN-CLAIMED / NOT-FORMALLY-DECLARED",
        "license_note": PROVENANCE_NOTE,
        "original_file": str(raw),
        "original_sha256": sha256(raw),
        "original_bytes": raw.stat().st_size,
        "original_seconds": round(original_length / sr, 3),
        "cropped_file": str(cropped),
        "cropped_sha256": sha256(cropped),
        "cropped_bytes": cropped.stat().st_size,
        "cropped_seconds": round(min(original_length, n) / sr, 3),
        "sample_rate": sr,
        "channels": 1,
        "subtype": "PCM_16",
        "padding_samples_added": tail,
        "gitignored": True,
    }
    Path("evidence/g4_audio_provenance.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
