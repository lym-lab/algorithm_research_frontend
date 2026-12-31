"""Train B comparison models from split-aware, real watermarked audio.

Generated examples are explicitly baseline-development data, not A's main
method. Each independently seeded segment carries a different 32-bit message.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.audio import load_audio, pcm16_roundtrip
from n038b.baselines import QIMWatermarker
from n038b.bits import random_bits
from n038b.features import coefficient_block
from n038b.models import require_torch
from n038b.training import TrainingConfig, train_model, evaluate_checkpoint


def create_examples(sources, raw, split, seed, per_source, ffmpeg):
    features, targets = [], []
    method = QIMWatermarker()
    # Each segment must carry all bits and repetitions; no labels are inferred
    # by resizing or by assigning 32 bits to an unrelated coefficient block.
    segment_samples = method.frame_length * method.repetitions * 32
    records = []
    for row in sources:
        if row["split"] != split:
            continue
        sr, audio = load_audio(Path(raw) / row["relative_path"], 16000, ffmpeg)
        count = len(audio) // segment_samples
        if per_source:
            count = min(count, per_source)
        for index in range(count):
            identity = f"{seed}:{row['source_id']}:{index}:{split}"
            payload_seed = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16)
            payload = random_bits(32, payload_seed)
            start = index * segment_samples
            marked, _ = method.embed(audio[start:start + segment_samples], payload, sr)
            features.append(coefficient_block(pcm16_roundtrip(marked), sr))
            targets.append(payload.astype(np.float32))
            records.append({"source_id": row["source_id"], "split": split,
                            "start": start, "end": start + segment_samples,
                            "payload_seed": payload_seed, "source_sha256": row["sha256"],
                            "method_version": "qim-v3-pcm16", "adapter": "b-stft-resize-v1-development"})
    if not features:
        raise ValueError(f"no usable examples for split {split}")
    return np.stack(features), np.stack(targets), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--model", choices=["cnn", "dcnn", "dnn", "dbn", "dnn_v2", "dbn_v2"], default="cnn")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="adam")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(3801, 3811)))
    parser.add_argument("--per-source", type=int, default=0, help="0 means all segments; nonzero is a development limit")
    parser.add_argument("--output", default="results/training")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--activation", choices=["relu", "swish", "sigmoid", "tanh", "sgelu"], default="relu")
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--rbm-epochs", type=int, default=5)
    args = parser.parse_args()
    torch, _ = require_torch()
    torch.set_num_threads(4)
    with Path(args.manifest).open(encoding="utf-8-sig") as stream:
        sources = list(csv.DictReader(stream))
    for seed in args.seeds:
        loaders, records = {}, []
        for split in ("train", "validation"):
            x, y, subset = create_examples(sources, args.raw, split, seed, args.per_source, args.ffmpeg)
            records.extend(subset)
            dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
            generator = torch.Generator().manual_seed(seed)
            loaders[split] = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                                        shuffle=split == "train", generator=generator)
        output = Path(args.output) / f"{args.model}_{args.optimizer}_{args.activation}_{seed}"
        output.mkdir(parents=True, exist_ok=True)
        (output / "examples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        config = TrainingConfig(model=args.model, optimizer=args.optimizer, epochs=args.epochs,
                                seed=seed, batch_size=args.batch_size, patience=args.patience,
                                activation=args.activation, eta=args.eta, rbm_epochs=args.rbm_epochs)
        result = train_model(loaders["train"], loaders["validation"], config, output)
        # Validation inference verifies checkpoint restoration without opening
        # the formal test partition during development.
        restored = evaluate_checkpoint(result["checkpoint"], loaders["validation"])
        (output / "validation_evaluation.json").write_text(json.dumps(restored, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "history"}))


if __name__ == "__main__":
    main()
