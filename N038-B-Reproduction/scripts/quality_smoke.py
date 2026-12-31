from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.audio import load_audio, pcm16_roundtrip
from n038b.bits import random_bits
from n038b.experiments import baseline_methods
from n038b.metrics import log_spectral_distance, segmented_pesq, snr_db, bit_error_rate


def main():
    root = Path(__file__).resolve().parents[1]
    # This source is assigned to training in the provisional manifest.
    sr, audio = load_audio(root.parent / "raw/musan/speech/librivox/speech-librivox-0000.wav")
    audio = audio[:30 * sr]
    bits = random_bits(32, 3801)
    rows = []
    for name, method in baseline_methods().items():
        marked, metadata = method.embed(audio, bits, sr)
        marked = pcm16_roundtrip(marked)
        rows.append({"method": name, "version": metadata.version, "seconds": 30,
                     "data_role": "single_training_source_development",
                     "ber": bit_error_rate(bits, method.extract(marked, metadata)),
                     "snr_db": snr_db(audio, marked),
                     "lsd_db": log_spectral_distance(audio, marked),
                     "pesq": segmented_pesq(audio, marked, sr)})
    destination = root / "results/quality_smoke.json"
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
