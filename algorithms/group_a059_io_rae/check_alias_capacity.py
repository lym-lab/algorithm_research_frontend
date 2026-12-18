"""Measure digital silence and a fixed storage requirement on two real-speech splits."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from alias_silence import BLOCK, _layout


def measure(root):
    results = {}
    for group in ("corpus", "heldout", "heldout_other"):
        directory = root / group
        rows = []
        for case in json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["cases"]:
            wav = (directory / case["file"]).read_bytes()
            assert sha256(wav).hexdigest() == case["sha256"]
            audio, _, blocks, count = _layout(wav)
            silent = np.all(blocks == 0, axis=1)
            silent[:(count + BLOCK - 1) // BLOCK] = False
            slots = int(silent.sum()) * BLOCK
            rows.append({"id": case["id"], "frames": audio.frames, "silent_slots": slots,
                         "capacity_bytes": max(0, (slots * 6 - count) // 8)})
        results[group] = rows
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "evaluation"
    results = measure(root)
    for group, rows in results.items():
        print(group, len(rows), "nonzero capacities", sum(row["capacity_bytes"] > 0 for row in rows),
              "median bytes", np.median([row["capacity_bytes"] for row in rows]))
    (root / "spoken_aliases/capacity.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
