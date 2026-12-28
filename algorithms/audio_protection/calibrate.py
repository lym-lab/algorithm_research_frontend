"""复算公开语料实验。只处理内存中的音频和临时向量，输出码本、汇总和计数。"""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import tarfile

import numpy as np
import soundfile as sf
from runtime import torch
from privacy import (WEIGHTS, embeddings, get_book, normalize_occurrence, project,
                     nearest, metrics)

SEED = 20261218
CAL = 1024
TEST = 1024


def group_commands(archive):
    # 同一说话人固定取哈希顺序前 6 个足一秒的命令，避免目录顺序影响。
    groups = defaultdict(list)
    with tarfile.open(archive, "r|gz") as bundle:
        for item in bundle:
            if not (item.isfile() and item.name.endswith(".wav") and
                    "_nohash_" in item.name and 32000 <= item.size <= 33000):
                continue
            name = item.name.lstrip("./")
            speaker = name.split("/")[-1].split("_nohash_")[0]
            tag = sha256(name.encode()).hexdigest()
            options = groups[speaker]
            if len(options) == 6 and tag >= options[-1][0]:
                continue
            data = bundle.extractfile(item).read()
            if len(data) != 32044:
                continue
            options.append((tag, data))
            options.sort()
            del options[6:]
    eligible = sorted(k for k, group in groups.items() if len(group) == 6)
    print("eligible speakers", len(eligible), flush=True)
    if len(eligible) < CAL + TEST:
        raise ValueError("足长样本不足，请检查语料的版本和完整性")
    chosen = np.random.default_rng(SEED).permutation(eligible)[:CAL+TEST]
    for key in chosen:
        signals = [sf.read(io.BytesIO(data), dtype="float32") for _, data in groups[key]]
        if any(rate != 16000 or x.shape != (16000,) for x, rate in signals):
            raise ValueError("命令语音并非 16 kHz 单声道 1 秒")
        yield np.stack([x for x, _ in signals]).reshape(2, 48000)


def collect(archive, device):
    vectors, batch = [], []
    for audio in group_commands(archive):
        batch.append(audio)
        if len(batch) == 16:
            emb = embeddings(torch.from_numpy(np.concatenate(batch)), device)
            vectors.append(emb.reshape(-1, 2, 192).mean(1))
            batch.clear()
            if len(vectors) % 20 == 0:
                print("processed", len(vectors)*16, flush=True)
    assert not batch
    return np.concatenate(vectors)


def evaluate(vectors, dest):
    cal, test = vectors[:CAL], vectors[CAL:]
    export, rows = {}, []
    for depth in (4, 5, 6):
        for run in range(1, 6):
            curve = get_book("sfvq", depth, run)
            vq = get_book("vq", depth, run)
            book, boundaries = normalize_occurrence(cal, curve)
            coords, _ = project(test, curve)
            if run == 1:
                export[f"book_{depth}"] = book
            methods = {"vq": nearest(test, vq), "normalized": nearest(test, book),
                       "interval": np.searchsorted(boundaries, coords)}
            for name, codes in methods.items():
                counts = np.bincount(codes, minlength=2**depth)
                if run == 1:
                    export[f"{name}_{depth}"] = counts
                rows.append(dict(bits=depth, run=run, method=name, n=TEST,
                                 **metrics(counts), counts=json.dumps(counts.tolist())))
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "calibration.npz", **export)
    with (dest / "privacy.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    for d in (4, 5, 6):
        for m in methods:
            subset = [r for r in rows if r["bits"] == d and r["method"] == m]
            print(d, m, {k: round(float(np.mean([r[k] for r in subset])), 5)
                         for k in ["kl_bits", "entropy_bits", "empty", "std", "sparsity"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, help="Speech Commands v0.02 压缩包")
    p.add_argument("--output", type=Path, default=Path("recomputed"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    print("extracting, device", args.device, flush=True)
    evaluate(collect(args.archive, torch.device(args.device)), args.output)

