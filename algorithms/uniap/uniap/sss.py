"""Optional Universal Sentence Encoder cosine scores for saved transcriptions.

Encoder URL/version is explicit; the paper does not specify a release. This
module does not substitute another embedding family and call it paper SSS.
Install tensorflow-hub==0.15.0 separately in the TF2 conversion environment.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--encoder", default="https://tfhub.dev/google/universal-sentence-encoder/4")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    import tensorflow_hub as hub
    if args.batch_size <= 0:
        p.error("positive batch size required")
    rows = [json.loads(line) for line in args.samples.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty transcription file")
    encoder = hub.load(args.encoder)
    results = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        ref = np.asarray(encoder([row["reference"] for row in batch]))
        hyp = np.asarray(encoder([row["hypothesis"] for row in batch]))
        denom = np.linalg.norm(ref, axis=1) * np.linalg.norm(hyp, axis=1)
        if np.any(denom == 0):
            raise ValueError("encoder produced zero vector")
        scores = (ref * hyp).sum(axis=1) / denom
        results.extend({"id": row["id"], "condition": row["condition"], "sss": float(score)} for row, score in zip(batch, scores))
    groups = {}
    for row in results:
        groups.setdefault(row["condition"], []).append(row["sss"])
    report = {"encoder": args.encoder, "mean_sss": {k: float(np.mean(v)) for k, v in groups.items()}, "samples": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["mean_sss"], indent=2))


if __name__ == "__main__":
    main()
