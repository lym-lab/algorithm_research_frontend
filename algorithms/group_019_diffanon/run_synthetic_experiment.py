"""Run the CPU-friendly toy-corpus DiffAnon experiment from scratch."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def run(args: list[str], env: dict[str, str]) -> None:
    command = [sys.executable, *args]
    print("\n$", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=HERE, env=env, check=True)


def train_frontend(component: str, root: Path, manifest: Path,
                   steps: int, seed: int, env: dict[str, str],
                   resume: bool = False) -> None:
    output = root / f"{component}.pt"
    args = [
        "pretrain_frontends.py", component, "--small", "--manifest", str(manifest),
        "--output", str(output), "--steps", str(steps), "--batch-size", "8",
        "--seconds", "0.8", "--seed", str(seed), "--device", "cpu",
    ]
    if resume:
        args.extend(["--resume", str(output)])
    run(args, env)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path,
                   default=Path("work/synthetic_run_repro"),
                   help="experiment output directory (relative to this package by default)")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    root = args.output.resolve() if args.output.is_absolute() else (HERE / args.output).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        p.error(f"choose a new or empty output directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    run([
        "generate_synthetic_corpus.py", "--output", str(root / "corpus"),
        "--seed", str(args.seed), "--speakers", "4",
        "--train-phrases", "24", "--valid-phrases", "6",
    ], env)
    train_manifest = root / "corpus" / "train.tsv"
    train_frontend("codec", root, train_manifest, 40, 11, env)
    train_frontend("codec", root, train_manifest, 1000, 21, env, resume=True)
    train_frontend("codec", root, train_manifest, 2000, 31, env, resume=True)
    train_frontend("mpm", root, train_manifest, 60, 12, env)
    train_frontend("mpm", root, train_manifest, 500, 22, env, resume=True)
    train_frontend("speaker", root, train_manifest, 800, 13, env)
    train_frontend("speaker", root, train_manifest, 400, 23, env, resume=True)

    for split in ("train", "valid"):
        run([
            "extract_features.py", "--manifest", str(root / "corpus" / f"{split}.tsv"),
            "--codec", str(root / "codec.pt"), "--mpm", str(root / "mpm.pt"),
            "--speaker", str(root / "speaker.pt"), "--output", str(root / f"features_{split}"),
            "--alignments", str(root / "corpus" / f"{split}_alignments.jsonl"),
            "--phone-vocab", str(root / "corpus" / "phone_vocab.json"),
            "--device", "cpu",
        ], env)
    run([
        "build_pseudo_speakers.py", "--audio-manifest", str(train_manifest),
        "--features", str(root / "features_train"), "--output", str(root / "pseudo_pool.npz"),
    ], env)
    run([
        "train.py", "--features", str(root / "features_train"),
        "--embedding-dim", "64", "--prosody-dim", "32", "--speaker-dim", "32",
        "--channels", "64", "--blocks", "4", "--frames", "48", "--batch-size", "4",
        "--steps", "2000", "--lr", "1e-4", "--log-every", "250",
        "--out", str(root / "diffusion.pt"), "--device", "cpu",
    ], env)
    run([
        "evaluate_synthetic_run.py", "--root", str(root), "--source-speaker", "spk00",
        "--pseudo-speaker", "spk01", "--utterance", "0", "--steps", "32", "--seed", "23",
    ], env)


if __name__ == "__main__":
    main()
