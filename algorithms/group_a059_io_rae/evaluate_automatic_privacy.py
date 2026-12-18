"""Evaluate two-phrase location and actual carrier playback without reference timestamps."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from automatic_privacy import locate, models, seal
from evaluate_attenuation import transcribe_whisper
from evaluate_natural import transcribe
from evaluate_reversible_attenuation import EVALUATION, PASSWORD


def evaluate(whisper_path, vosk_path, output):
    whisper, vosk = models(whisper_path, vosk_path)
    manifest = EVALUATION / "multispan_alignment" / "manifest.json"
    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    rows = []
    for case in cases:
        wav = (EVALUATION / case["cohort"] / (case["id"] + ".wav")).read_bytes()
        if sha256(wav).hexdigest() != case["source_sha256"]:
            raise ValueError("Fixture mismatch")
        phrases = [span["phrase"] for span in case["spans"]]
        locations = locate(wav, phrases, whisper, vosk)
        row = {"id": case["id"], "locations": locations, "playback": []}
        if all(item["status"] == "located" for item in locations):
            for margin in (0, 40, 80):
                carrier, mode, intervals = seal(wav, locations, PASSWORD, margin)
                row["playback"].append({"margin_ms": margin, "mode": mode, "exact": True,
                                        "ranges": [[item.first, item.last] for item in intervals],
                                        "vosk": transcribe(vosk, carrier),
                                        "whisper": transcribe_whisper(whisper, carrier)})
        rows.append(row)
        print(len(rows), case["id"], len(row["playback"]), flush=True)
    result = {"manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EVALUATION / "automatic_privacy" / "playback.json")
    args = parser.parse_args()
    evaluate(args.whisper_model, args.vosk_model, args.output)
