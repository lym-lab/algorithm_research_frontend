"""Paired V4/V5 evaluation for E20. Independent runner, separate from historical results."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import interface20 as api  # set numerical library thread counts before importing numpy
import numpy as np
import scipy
from scipy.io import wavfile

import train20
from curve import decode
from n038 import attacks

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ("clean", "speed105", "lowpass4k", "mp3_64k")
LENGTH = 64000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_pcm(blob):
    rate, audio = wavfile.read(io.BytesIO(blob))
    if rate != 16000 or audio.dtype != np.int16 or audio.ndim != 1:
        raise ValueError("Expected 16 kHz mono PCM16 WAV")
    if len(audio) < LENGTH:
        raise ValueError("Each WAV must contain at least four seconds")
    return audio


def segments(args):
    if args.synth_zip:
        manifest = json.loads((ROOT / "docs/synthetic_manifest.json").read_bytes())
        with zipfile.ZipFile(args.synth_zip) as archive:
            for f in manifest["files"]:
                blob = archive.read("test_synth_v1/" + f["file"])
                if sha(blob) != f["sha256"]:
                    raise ValueError("Input hash mismatch: " + f["id"])
                x = load_pcm(blob)
                for r in manifest["segments"]:
                    if r["id"] == f["id"]:
                        part = x[r["start"]:r["stop"]]
                        if len(part) != LENGTH or sha(part.tobytes()) != r["pcm_sha256"]:
                            raise ValueError("Segment mismatch: " + str(r["idx"]))
                        yield "test_synth_v1", r["id"], r["start"], part
        return
    if args.wav_dir:
        files = sorted(p for p in args.wav_dir.iterdir() if p.suffix.lower() == ".wav")
        if not files or len({p.stem for p in files}) != len(files):
            raise ValueError("Need WAV files with unique stems")
    else:
        files = [api.ROOT / "demo20/carrier.wav"]
    for path in files:
        x = load_pcm(path.read_bytes())
        # Keep a short tail with the last full segment, as in E20 validation.
        for start in range(0, len(x), LENGTH):
            stop = len(x) if len(x) - start < 2 * LENGTH else start + LENGTH
            yield "external" if args.wav_dir else "demo", path.stem, start, x[start:stop]
            if stop == len(x):
                break


def perturb(marked, condition):
    if condition == "clean":
        return marked
    x = marked.astype(np.float64) / 32768
    if condition == "speed105":
        y = attacks.time_stretch(x, 1.05)
        y = np.pad(y, (0, len(x) - len(y)))
    elif condition == "lowpass4k":
        y = attacks.lowpass(x, 4000)
    elif condition == "mp3_64k":
        y = attacks.mp3(x, 64)
    else:
        raise ValueError(condition)
    return np.clip(np.floor(y * 32768), -32768, 32767).astype("<i2")


def paired_rows(record, seed, conditions):
    split, name, start, x = record
    key = int(np.random.default_rng(7200 + seed).integers(1, 65521))
    image, bits = train20.message((x, split, name, start), seed, key)
    base = dict(split=split, recording=name, start=start, samples=len(x), seed=seed,
                pcm_sha256=sha(x.tobytes()), payload_sha256=sha(bits.tobytes()))
    for group in ("v4", "v5"):
        marked, meta = api.embed(x, bits, seed, group)
        mse = float(np.mean(((marked.astype(float) - x) / 32768) ** 2))
        for cond in conditions:
            received = perturb(marked, cond)
            pred, raw, steps, residual = api.extract(received, meta, padded=cond == "speed105")
            try:
                exact = int(np.array_equal(decode(pred, key), image))
            except ValueError:
                exact = 0
            yield dict(**base, group=group, condition=cond, model_sha256=meta["model_sha256"],
                       mse=mse, raw_errors=int(np.count_nonzero(raw != bits)),
                       errors=int(np.count_nonzero(pred != bits)), bits=bits.size,
                       exact=exact, steps=steps, residual=residual)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"], row["condition"]].append(row)
    for (group, condition), block in grouped.items():
        seeds = sorted({r["seed"] for r in block})
        psnr = []
        for seed in seeds:
            parts = [r for r in block if r["seed"] == seed]
            mse = sum(r["mse"] * r["samples"] for r in parts) / sum(r["samples"] for r in parts)
            psnr.append(-10 * math.log10(mse) if mse else math.inf)
        bits = sum(r["bits"] for r in block)
        errors = sum(r["errors"] for r in block)
        yield dict(group=group, condition=condition, seeds=len(seeds), images=len(block),
                   exact=sum(r["exact"] for r in block), bits=bits,
                   raw_errors=sum(r["raw_errors"] for r in block), errors=errors,
                   bit_accuracy_pct=100 * (1 - errors / bits), mean_embed_psnr_db=np.mean(psnr))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synth-zip", type=Path, help="Original N038_extra_v1.zip")
    source.add_argument("--wav-dir", type=Path, help="Local directory with 16 kHz mono PCM16 WAVs")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(121, 131), default=[121])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS[:3]))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "paired")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.conditions)) != len(args.conditions):
        parser.error("Seeds and conditions must be unique")
    ffmpeg = None
    if "mp3_64k" in args.conditions:
        if not shutil.which("ffmpeg"):
            parser.error("Install FFmpeg with libmp3lame for mp3_64k")
        ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    if args.out.exists():
        parser.error("Output already exists. Choose a new directory with --out.")
    args.out.mkdir(parents=True)
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                ffmpeg=ffmpeg, seeds=args.seeds, conditions=args.conditions, complete=False)
    report = args.out / "run.json"
    report.write_text(json.dumps(info, indent=2), encoding="utf8")
    rows = []
    with (args.out / "segments.csv").open("x", encoding="utf-8-sig", newline="") as f:
        for i, record in enumerate(segments(args), 1):
            for seed in args.seeds:
                for row in paired_rows(record, seed, args.conditions):
                    if not rows:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
            f.flush()
            print("segment", i, record[1], record[2], flush=True)
    if not rows:
        raise ValueError("No input segments")
    summary = list(summarize(rows))
    with (args.out / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for r in summary:
        print(r["group"], r["condition"], f'{r["exact"]}/{r["images"]} exact, '
              f'{r["errors"]}/{r["bits"]} errors')
    info.update(complete=True, rows=len(rows))
    report.write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
