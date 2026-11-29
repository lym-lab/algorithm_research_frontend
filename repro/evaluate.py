"""Run a resumable evaluation on the published watermarking checkpoints."""

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from distortions import resample, traditional
from methods import METHODS, AlignMark
from reconstruction import Reconstructions


def per_sample_seed(*fields):
    data = "\0".join(map(str, fields)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def load_mono(path, target_rate):
    samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
    return resample(samples.mean(axis=1), source_rate, target_rate)


def quality_metrics(original, marked, rate):
    from pesq import pesq
    from pystoi import stoi

    length = min(len(original), len(marked))
    original, marked = original[:length], marked[:length]
    clean = original.astype(np.float64) - np.mean(original)
    estimate = marked.astype(np.float64) - np.mean(marked)
    projection = clean * (np.dot(estimate, clean) / max(np.dot(clean, clean), 1e-12))
    residual = estimate - projection
    ratio = (np.dot(projection, projection) + 1e-12) / (np.dot(residual, residual) + 1e-12)
    return float(pesq(rate, original, marked, "wb")), float(stoi(original, marked, rate)), float(10 * np.log10(ratio))


def checked_audio(samples):
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not len(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("Empty or non-finite waveform")
    return np.clip(samples, -1, 1)


def payloads(rows, nbits, seed):
    if len(rows) > (1 << nbits):
        raise ValueError("Unique watermark capacity exceeded")
    ranked = np.random.default_rng(seed).permutation(1 << nbits)
    bits = ((ranked[:len(rows), None] >> np.arange(nbits - 1, -1, -1)) & 1).astype(np.uint8)
    return dict(zip([row["id"] for row in rows], bits, strict=True)), bits


def score(bits, label, candidates):
    correct = int(np.count_nonzero(bits == label))
    hamming = np.count_nonzero(candidates != bits, axis=1)
    nearest = int(hamming.min())
    true_distance = len(bits) - correct
    false_unique = int(nearest != true_distance or np.count_nonzero(hamming == nearest) > 1)
    return correct, false_unique


def open_results(path, scope):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=45)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
            sample TEXT, distortion TEXT, nbits INTEGER, bits_correct INTEGER, far_error INTEGER,
            payload TEXT, decoded TEXT, elapsed_seconds REAL,
            PRIMARY KEY (sample, distortion)
        );
        CREATE TABLE IF NOT EXISTS quality (
            sample TEXT PRIMARY KEY, pesq REAL, stoi REAL, si_snr REAL
        );
    """)
    encoded = json.dumps(scope, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('scope', ?)", (encoded,))
    stored = db.execute("SELECT value FROM metadata WHERE key='scope'").fetchone()[0]
    if stored != encoded:
        raise ValueError(f"{path} already belongs to a different evaluation")
    db.commit()
    return db


def read_rows(paths):
    rows = [row for path in paths for row in json.loads(path.read_text())]
    rows.sort(key=lambda row: row["id"])
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate evaluation clip IDs")
    return rows


def register_predictions(db, sample_id, distortion, label, decoded, candidates, start):
    decoded = np.asarray(decoded).reshape(-1)
    if decoded.shape != label.shape or np.any((decoded != 0) & (decoded != 1)):
        raise ValueError(f"{distortion}: invalid decoded watermark {decoded}")
    correct, far_error = score(decoded, label, candidates)
    db.execute(
        "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (sample_id, distortion, len(label), correct, far_error, "".join(map(str, label)),
         "".join(map(str, decoded)), time.monotonic() - start),
    )
    db.commit()


@torch.inference_mode()
def run(args):
    protocol = json.loads(args.protocol.read_text())
    corpus = read_rows(args.manifest)
    seed, rate = protocol["seed"], protocol["sample_rate"]
    if args.limit and len(corpus) > args.limit:
        rng = np.random.default_rng(seed + 17)
        selection = sorted(rng.choice(len(corpus), size=args.limit, replace=False))
        corpus = [corpus[int(i)] for i in selection]
    if not corpus:
        raise ValueError("Empty selection")
    distortions = args.distortion or ["Identity", *protocol["reconstruction"], *protocol["traditional"]]
    for name in distortions:
        if name != "Identity" and name not in protocol["reconstruction"] and name not in protocol["traditional"]:
            raise ValueError(f"Unknown distortion {name}")
    nbits = 10 if args.method == "TimbreWM" else 16
    labels, candidates = payloads(corpus, nbits, per_sample_seed(seed, nbits, "messages"))
    scope = {
        "method": args.method, "variant": args.variant, "protocol": protocol,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else "published",
        "samples": [row["id"] for row in corpus],
    }
    db = open_results(args.output, scope)
    existing = set(db.execute("SELECT sample, distortion FROM predictions"))
    existing_quality = {sample for sample, in db.execute("SELECT sample FROM quality")}
    upstream = args.upstream.resolve()
    if args.method == "Ours":
        model = AlignMark(upstream, args.device, args.checkpoint, args.variant)
    else:
        model = METHODS[args.method](upstream, args.device)
    reconstructors = Reconstructions(upstream, args.device, protocol["reconstruction"])
    print(f"Running {args.method} on {len(corpus)} clips x {len(distortions)} conditions", flush=True)
    started = time.monotonic()
    for index, row in enumerate(corpus, 1):
        sample_id = row["id"]
        open_conditions = [name for name in distortions if (sample_id, name) not in existing]
        need_quality = args.quality and sample_id not in existing_quality
        if not open_conditions and not need_quality:
            continue
        source = checked_audio(load_mono(row["path"], rate))
        label = labels[sample_id]
        marked = checked_audio(model.embed(source, label.tolist(), rate))
        if args.audio_dir:
            args.audio_dir.mkdir(parents=True, exist_ok=True)
            sf.write(args.audio_dir / (sample_id.replace("/", "__") + ".wav"), marked, rate, subtype="PCM_16")
        if need_quality:
            db.execute("INSERT INTO quality VALUES (?, ?, ?, ?)", (sample_id, *quality_metrics(source, marked, rate)))
            db.commit()
        for name in open_conditions:
            t0 = time.monotonic()
            rng = np.random.default_rng(per_sample_seed(seed, name, sample_id))
            if name == "Identity":
                altered = marked
            elif name in protocol["reconstruction"]:
                altered = reconstructors.apply(name, marked, rate, rng)
            else:
                altered = traditional(name, protocol["traditional"][name], marked, rate, rng)
            decoded = model.decode(checked_audio(altered), rate)
            register_predictions(db, sample_id, name, label, decoded, candidates, t0)
        if index == 1 or index % 20 == 0 or index == len(corpus):
            print(f"{args.method} {index}/{len(corpus)} {time.monotonic() - started:.1f}s", flush=True)
    total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    print(f"{args.method}: {total} prediction rows saved to {args.output}", flush=True)
    db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--manifest", required=True, nargs="+", type=Path)
    parser.add_argument("--protocol", default=Path(__file__).with_name("protocol.json"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", default="full", choices=["full", "no_fusion", "no_vad", "no_pyramid"])
    parser.add_argument("--distortion", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--audio-dir", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve()
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()
