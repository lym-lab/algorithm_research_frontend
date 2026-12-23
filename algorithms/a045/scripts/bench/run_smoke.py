#!/usr/bin/env python3
"""Five-clip smoke benchmark for the A045 next stage.

This runner applies NO threshold and makes NO reproduction claim.  It records
raw A / A_T / P scores, SNR / PESQ / STOI, attack metadata, and audio hashes
for a small deterministic subset of the independent test speakers.

Usage:
    .venv/bin/python scripts/bench/run_smoke.py
    .venv/bin/python scripts/bench/run_smoke.py --ids test:... --conditions NA MP3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

VARIANTS = [
    "clean",
    "A",
    "A_T",
    "P",
    "Parallel_A_P",
    "Parallel_AT_P",
    "PA_TFM",
    "MaskNet_AT_P",
]
CONDITIONS = ["NA", "MP3", "OPUS", "GN20", "RS8", "LP3400"]
MANIFEST = REPO / "data/bench/manifest.json"
DEFAULT_OUT = REPO / "evidence/bench/smoke"

CONTAINS = {
    "clean": set(),
    "A": {"A"},
    "A_T": {"A_T"},
    "P": {"P"},
    "Parallel_A_P": {"A", "P"},
    "Parallel_AT_P": {"A_T", "P"},
    "PA_TFM": {"A", "P"},
    "MaskNet_AT_P": {"A_T", "P"},
}

PAYLOAD_NOTE = (
    "A_bit_acc is the official detector's 16-bit message accuracy; it is only "
    "meaningful for variants containing the base A watermark. A_T_bit_acc is "
    "meaningful for variants containing the adapted watermark. Cross-detector "
    "bit accuracy is recorded as a diagnostic and must not be read as success."
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().numpy().astype("<f4", copy=False)
    return sha256_bytes(arr.tobytes())


def git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def package_versions() -> dict:
    import importlib.metadata as md

    out = {}
    for name in ["numpy", "scipy", "soundfile", "torch", "torchaudio",
                 "pesq", "pystoi", "matplotlib"]:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def environment() -> dict:
    status = git(["status", "--porcelain"], REPO) or ""
    dirty_paths = [line[3:] for line in status.splitlines() if line.strip()]
    weights = {}
    for rel in [
        "weights/generator.pt",
        "weights/detector.pt",
        "weights/masknet.pt",
        "weights/converted/generator_base.restricted.pt",
        "weights/converted/detector_base.restricted.pt",
    ]:
        path = REPO / rel
        weights[rel] = {
            "bytes": path.stat().st_size,
            "sha256": C.sha256_file(path),
        }
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "packages": package_versions(),
        "cuda": torch.version.cuda,
        "git_head": git(["rev-parse", "HEAD"], REPO),
        "git_dirty": bool(status),
        "git_dirty_paths": dirty_paths,
        "history_worktree_head": git(["rev-parse", "HEAD"], C.WORKTREE),
        "weights": weights,
        "manifest_sha256": C.sha256_file(MANIFEST),
    }


def load_test_samples(ids: list[str] | None) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    rows = {row["id"]: row for row in manifest["samples"]["test"]}
    wanted = ids or manifest["smoke_ids"]
    missing = [i for i in wanted if i not in rows]
    if missing:
        raise SystemExit(f"unknown smoke ids: {missing}")
    return [rows[i] for i in wanted]


def save_wave(path: Path, wave: torch.Tensor, root: Path) -> dict:
    info = C.save_float(path, wave)
    info["path"] = str(path.relative_to(root))
    return info


def flatten_quality(prefix: str, q: dict | None) -> dict:
    names = ["snr_db", "pesq_wb", "stoi", "residual_rms",
             "max_abs_residual", "output_peak_abs", "clip_fraction"]
    key = (lambda name: f"{prefix}_{name}") if prefix else (lambda name: name)
    if not q:
        return {key(name): None for name in names}
    return {
        key("snr_db"): q["snr_db"],
        key("pesq_wb"): q.get("pesq_wb"),
        key("stoi"): q.get("stoi"),
        key("residual_rms"): q["residual_rms"],
        key("max_abs_residual"): q["max_abs_residual"],
        key("output_peak_abs"): q["output_peak_abs"],
        key("clip_fraction"): q["clip_fraction"],
    }


CSV_FIELDS = [
    "sample_id", "speaker_id", "gender", "duration_sec", "variant", "condition",
    "is_watermarked", "contains_A", "contains_A_T", "contains_P",
    "A", "A_T", "P", "P_rounded", "A_bit_acc", "A_T_bit_acc",
    "A_windows", "A_T_windows",
    "snr_db", "pesq_wb", "stoi", "residual_rms", "max_abs_residual",
    "output_peak_abs", "clip_fraction",
    "vs_attacked_clean_snr_db", "vs_attacked_clean_pesq_wb",
    "vs_attacked_clean_stoi",
    "attack_bytes", "attack_bitrate_kbps",
]


def csv_row(sample: dict, variant: str, cond: str, rec: dict) -> dict:
    s = rec["scores"][cond]
    q = rec["quality_end_to_end"][cond]
    qc = (rec["quality_vs_attacked_clean"].get(cond)
          if variant != "clean" and cond != "NA" else None)
    attack = rec["attack_meta"][cond]
    row = {
        "sample_id": sample["id"],
        "speaker_id": sample["speaker_id"],
        "gender": sample["gender"],
        "duration_sec": sample["duration_sec"],
        "variant": variant,
        "condition": cond,
        "is_watermarked": variant != "clean",
        "contains_A": "A" in CONTAINS[variant],
        "contains_A_T": "A_T" in CONTAINS[variant],
        "contains_P": "P" in CONTAINS[variant],
        "A": s["A"],
        "A_T": s["A_T"],
        "P": s["P"],
        "P_rounded": s["P_rounded"],
        "A_bit_acc": s["A_bit_acc"],
        "A_T_bit_acc": s["A_T_bit_acc"],
        "A_windows": s["A_windows"],
        "A_T_windows": s["A_T_windows"],
        **flatten_quality("", q),
        "vs_attacked_clean_snr_db": (
            qc["snr_db"] if qc else None
        ),
        "vs_attacked_clean_pesq_wb": (
            qc.get("pesq_wb") if qc else None
        ),
        "vs_attacked_clean_stoi": (
            qc.get("stoi") if qc else None
        ),
        "attack_bytes": attack.get("bytes"),
        "attack_bitrate_kbps": attack.get("approx_bitrate_kbps"),
    }
    return row


def run(args: argparse.Namespace) -> None:
    outdir = Path(args.out).resolve()
    audio_dir = outdir / "audio"
    outdir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    samples = load_test_samples(args.ids)
    variants = args.variants
    conditions = args.conditions
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")
    if "NA" not in conditions:
        raise SystemExit("NA must be included as the clean reference condition")

    started = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env = environment()
    print(f"[env] {json.dumps(env['packages'])}", flush=True)
    print("[load] models", flush=True)
    models = C.load_models(threads=args.threads)
    load_seconds = round(time.time() - started, 4)
    print(f"[load] done in {load_seconds}s", flush=True)

    run_doc = {
        "schema": "a045.smoke.v1",
        "run_id": run_id,
        "generated_at": utc_now(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "config": {
            "sample_ids": [s["id"] for s in samples],
            "variants": variants,
            "conditions": conditions,
            "message": C.MESSAGE,
            "sample_rate_hz": C.SR,
            "save_attacked_audio_for_first_sample_only": True,
            "threads": args.threads,
        },
        "identity_notes": {
            "A": "official AudioSeal base generator/detector",
            "A_T": "released step-600 adapted AudioSeal, historical constraints",
            "P": "PerTh decoder confidence, not an independent detector",
            "Parallel_A_P": "direct A+P addition, paper Eq.1 baseline",
            "Parallel_AT_P": "diagnostic A_T+P addition, not a paper main-table row",
            "PA_TFM": "independent Eq.4 implementation with self-chosen constants",
            "MaskNet_AT_P": "historical v0.2.0-latent600 router, not paper-validated",
            "clean": "no-watermark control",
        },
        "caveats": [
            "Five clips from five of the ten independent test speakers; exploratory only.",
            "All audio is LibriSpeech dev-clean, not the paper's test-clean + Common Voice.",
            "No threshold is applied; no TPR/FPR is computed in this runner.",
            "P is PerTh decoder confidence; PerTh has no independent detector.",
            "MaskNet_AT_P uses the historical release router; dynamic checks show near-identity masks.",
            "MP3/Opus use libsndfile defaults, not the paper's unspecified attack settings.",
            "End-to-end quality compares attacked watermarked audio against the original clean clip.",
            "vs_attacked_clean quality compares attacked watermarked audio against attacked clean audio.",
            "GN20 uses a fixed seed and the same noise tensor for all variants of a clip.",
        ],
        "payload_note": PAYLOAD_NOTE,
        "environment": env,
        "model_load_seconds": load_seconds,
        "samples": [],
        "timing": {},
    }

    csv_rows: list[dict] = []
    total_sample_seconds = 0.0

    for index, sample in enumerate(samples):
        sample_started = time.time()
        safe_id = sample["id"].replace(":", "_")
        print(f"[sample {index + 1}/{len(samples)}] {sample['id']} "
              f"{sample['duration_sec']}s {sample['gender']}", flush=True)

        t0 = time.time()
        x = C.load_wave(Path(sample["wav_path"]))
        load_wave_s = time.time() - t0

        t0 = time.time()
        residuals = C.make_residuals(models, x)
        residual_s = time.time() - t0

        t0 = time.time()
        built = C.build_variants(models, x, residuals)
        build_s = time.time() - t0

        rec = {
            "id": sample["id"],
            "speaker_id": sample["speaker_id"],
            "gender": sample["gender"],
            "duration_sec": sample["duration_sec"],
            "wav_path": sample["wav_path"],
            "wav_sha256": sample["wav_sha256"],
            "n_samples": int(x.shape[-1]),
            "timing": {
                "load_wave_seconds": round(load_wave_s, 4),
                "residuals_seconds": residual_s,
                "build_variants_seconds": round(build_s, 4),
            },
            "variants": {},
        }

        for variant in variants:
            if variant not in built:
                raise RuntimeError(f"variant not built: {variant}")
            rec["variants"][variant] = {
                "identity": built[variant]["identity"],
                "waveform_sha256": tensor_sha256(built[variant]["waveform"]),
                "diagnostics": built[variant].get("diagnostics"),
                "scores": {},
                "quality_end_to_end": {},
                "quality_vs_attacked_clean": {},
                "attack_meta": {},
                "audio": {},
            }

        for cond in conditions:
            print(f"  [cond] {cond}", flush=True)
            attacked: dict[str, torch.Tensor] = {}
            for variant in variants:
                wave = built[variant]["waveform"]
                t0 = time.time()
                att, meta = C.attack(wave, cond)
                attack_s = time.time() - t0
                t0 = time.time()
                scores = C.score(models, att)
                score_s = time.time() - t0
                t0 = time.time()
                q = C.quality(x, att)
                quality_s = time.time() - t0
                attacked[variant] = att

                item = rec["variants"][variant]
                item["scores"][cond] = scores
                item["quality_end_to_end"][cond] = q
                item["attack_meta"][cond] = {
                    **meta, "attack_seconds": round(attack_s, 4),
                    "score_seconds": round(score_s, 4),
                    "quality_seconds": round(quality_s, 4),
                }

                if cond != "NA" and variant != "clean":
                    t0 = time.time()
                    qc = C.quality(attacked["clean"], att)
                    item["quality_vs_attacked_clean"][cond] = qc
                    item["attack_meta"][cond]["quality_vs_clean_seconds"] = round(
                        time.time() - t0, 4)

                save = cond == "NA" or index == 0
                if save:
                    path = audio_dir / safe_id / variant / f"{cond}.wav"
                    item["audio"][cond] = save_wave(path, att, REPO)
                else:
                    item["audio"][cond] = None

                csv_rows.append(csv_row(sample, variant, cond, item))

        sample_seconds = time.time() - sample_started
        total_sample_seconds += sample_seconds
        rec["timing"]["sample_total_seconds"] = round(sample_seconds, 4)
        rec["timing"]["residual_seconds"] = residuals["seconds"]
        rec["timing"]["residual_power"] = residuals["residual_power"]
        run_doc["samples"].append(rec)

        partial = outdir / "run.partial.json"
        partial.write_text(json.dumps(run_doc, ensure_ascii=False, indent=2))
        print(f"  [done] {sample_seconds:.1f}s", flush=True)

    elapsed = time.time() - started
    run_doc["timing"] = {
        "total_seconds": round(elapsed, 4),
        "model_load_seconds": load_seconds,
        "sample_seconds_total": round(total_sample_seconds, 4),
        "sample_seconds_mean": round(total_sample_seconds / len(samples), 4),
    }
    run_doc["generated_at_end"] = utc_now()
    run_doc["counts"] = {
        "samples": len(samples),
        "variants": len(variants),
        "conditions": len(conditions),
        "rows": len(csv_rows),
    }

    (outdir / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2))
    with (outdir / "metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    (outdir / "run.partial.json").unlink(missing_ok=True)
    print(f"[out] {outdir}", flush=True)
    print(f"[time] {elapsed:.1f}s total", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())