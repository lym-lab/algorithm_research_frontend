"""One known A-validation source, fresh payload: integration, not A result replay.

No unknown train/test source is opened. Raw/prepared identity is not yet
certified, so no p-values or paired comparison with A's CSV are calculated.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.a48 import A48Adapter
from n038b.audio import resolve_ffmpeg
from n038b.manifest import sha256_file
from n038b.metrics import classification_metrics


def main():
    root = Path(__file__).resolve().parents[1]
    path = root.parent / "raw/musan/speech/librivox/speech-librivox-0074.wav"
    sr, samples = wavfile.read(path, mmap=True)
    if sr != 16000 or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("Unexpected validation integration audio format")
    wave = np.asarray(samples[:64000]).copy()
    payload = np.random.default_rng(480121).integers(0, 2, 1024, dtype="u1")
    rows = []
    for seed in (121, 129):
        adapter = A48Adapter(seed)
        marked, public = adapter.embed(wave, payload)
        functions = importlib.import_module("n038.attacks")
        x = marked.astype(np.float64) / 32768
        stretched = functions.time_stretch(x, 1.05)
        stretched = np.pad(stretched, (0, max(0, len(x)-len(stretched))))[:len(x)]
        variants = {"clean": x, "mp3_64kbps": functions.mp3(x, 64, ffmpeg=resolve_ffmpeg()),
                    "time_scale_1.05_endpad": stretched,
                    "lowpass_4khz_order4_zero_phase": functions.lowpass(x, 4000)}
        for condition, audio in variants.items():
            audio = np.pad(audio, (0, max(0, len(x)-len(audio))))[:len(x)]
            probabilities = adapter.predict(audio, public)
            predicted = (probabilities >= .5).astype("u1")
            rows.append({"scope": "integration_only_fresh_payload_not_paired_A_replay",
                         "recording": path.stem, "raw_sha256": sha256_file(path),
                         "start_sample": 0, "end_sample": len(wave), "seed": seed,
                         "ciphertext_generator_seed": 480121,
                         "ciphertext_sha256": hashlib.sha256(payload.tobytes()).hexdigest(),
                         "condition": condition, "errors": int((predicted != payload).sum()),
                         "bits": len(payload), "public_keys": sorted(public),
                         "metrics": classification_metrics(payload, predicted)})
    output = root / "results/a48_real_audio_integration.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row["seed"], row["condition"], row["errors"], "/", row["bits"])


if __name__ == "__main__":
    main()
