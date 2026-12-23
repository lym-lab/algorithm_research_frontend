#!/usr/bin/env python3
"""Resumable 30-clip formal benchmark for A045.

Design:
  * one JSON record + one CSV + audio directory per sample;
  * completed samples are skipped when the config signature matches;
  * failed samples keep their traceback and are retried on the next run;
  * all raw scores, SNR/PESQ/STOI, attack metadata, audio hashes and timing
    are retained;
  * no threshold is applied and no TPR/FPR is computed here.

Usage:
    .venv/bin/python scripts/bench/run_formal.py --threads 4
    .venv/bin/python scripts/bench/run_formal.py --ids test:... --variants clean A --conditions NA
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import run_smoke  # noqa: E402

VARIANTS = ["clean", "A", "A_T", "P", "Parallel_A_P",
            "Parallel_AT_P", "PA_TFM", "MaskNet_AT_P"]
CONDITIONS = ["NA", "MP3", "OPUS", "GN20", "RS8", "LP3400"]
MANIFEST = REPO / "data/bench/manifest.json"
DEFAULT_OUT = REPO / "evidence/bench/formal30"
SCHEMA = "a045.formal30.v1"
ATTACK_SEED_BASE = 20261121

ROLE = {
    "clean": "control",
    "A": "main",
    "P": "main",
    "Parallel_A_P": "main",
    "A_T": "diagnostic_presence_only",
    "Parallel_AT_P": "diagnostic",
    "PA_TFM": "independent_diagnostic",
    "MaskNet_AT_P": "diagnostic_saturation",
}
PRIMARY = {
    "clean": "",
    "A": "A",
    "A_T": "A_T",
    "P": "P",
    "Parallel_A_P": "A+P",
    "Parallel_AT_P": "A_T+P",
    "PA_TFM": "A+P (fused)",
    "MaskNet_AT_P": "A_T+P (routed)",
}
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
    "A_bit_acc is the official detector's exact 16-bit message accuracy and is "
    "meaningful only for variants carrying the official A watermark. A_T_bit_acc "
    "is diagnostic only: the released step-600 adapted decoder is known to ignore "
    "the requested message (see docs/bench/AT_PAYLOAD_DIAGNOSIS.md); it must not "
    "be reported as a successful payload reproduction."
)

CSV_FIELDS = [
    "sample_id", "speaker_id", "gender", "duration_sec",
    "variant", "variant_role", "condition", "is_watermarked",
    "contains_A", "contains_A_T", "contains_P", "primary_channels",
    "A", "A_T", "P", "P_rounded", "A_bit_acc", "A_T_bit_acc",
    "A_windows", "A_T_windows",
    "snr_db", "pesq_wb", "stoi", "residual_rms", "max_abs_residual",
    "output_peak_abs", "clip_fraction",
    "vs_attacked_clean_snr_db", "vs_attacked_clean_pesq_wb",
    "vs_attacked_clean_stoi",
    "attack_bytes", "attack_bitrate_kbps",
    "attack_seconds", "score_seconds", "quality_seconds",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str, log_path: Path | None = None) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        with log_path.open("a") as fh:
            fh.write(line + "\n")


def sha256_file(path: Path) -> str:
    return C.sha256_file(path)


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().numpy().astype("<f4", copy=False)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def build_config(args, samples: list[dict], env: dict) -> dict:
    code_sha = sha256_file(Path(__file__).resolve())
    core = {
        "schema": SCHEMA,
        "ids": [s["id"] for s in samples],
        "variants": args.variants,
        "conditions": args.conditions,
        "message": C.MESSAGE,
        "sample_rate_hz": C.SR,
        "threads": args.threads,
        "save_audio": args.save_audio,
        "attack_seed_policy": "GN20: 20261121 + sample_index; other attacks deterministic",
        "code_sha256": code_sha,
        "manifest_sha256": env["manifest_sha256"],
        "weights": env["weights"],
        "packages": env["packages"],
        "history_worktree_head": env["history_worktree_head"],
    }
    signature = hashlib.sha256(canonical(core).encode()).hexdigest()
    return {
        **core,
        "config_signature": signature,
        "generated_at": utc_now(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "environment": env,
        "identity_notes": {
            "A": "official AudioSeal base generator/detector",
            "A_T": "released step-600 adapted AudioSeal, historical constraints; payload known broken",
            "P": "PerTh generator/decoder confidence, not an independent detector",
            "Parallel_A_P": "direct A+P addition, alpha=1",
            "Parallel_AT_P": "diagnostic A_T+P addition, not a paper main-table row",
            "PA_TFM": "independent Eq.4 implementation with self-chosen constants; default is detection-failed",
            "MaskNet_AT_P": "historical v0.2.0-latent600 router, saturation diagnostic only",
            "clean": "no-watermark control",
        },
        "caveats": [
            "Thirty LibriSpeech dev-clean clips from ten independent test speakers; not the paper corpus.",
            "No threshold is applied; no TPR/FPR is computed in this runner.",
            "P is PerTh decoder confidence; PerTh has no independent detector.",
            "A_T payload is known to be near-random; A_T is presence-only diagnostic.",
            "PA-TFM uses self-chosen constants and the default operating point fails detection; tuned variants are excluded from this run.",
            "MaskNet_AT_P uses the historical release router; masks are near-identity and this is not paper MaskNet.",
            "MP3/Opus use libsndfile defaults, not the paper's unspecified attack settings.",
            "End-to-end quality compares against the original clean clip; vs_attacked_clean compares against attacked clean.",
            "GN20 uses one deterministic noise tensor per sample, shared across variants.",
            "Audio is saved for every variant/condition as float WAV; hashes are recorded.",
        ],
        "payload_note": PAYLOAD_NOTE,
    }


def load_manifest_samples(ids: list[str] | None) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    rows = {row["id"]: row for row in manifest["samples"]["test"]}
    wanted = ids or [row["id"] for row in manifest["samples"]["test"]]
    missing = [i for i in wanted if i not in rows]
    if missing:
        raise SystemExit(f"unknown test ids: {missing}")
    return [rows[i] for i in wanted]


def record_path(out: Path, sample: dict) -> Path:
    return out / "samples" / sample["id"].replace(":", "_") / "record.json"


def record_complete(rec: dict, config: dict, out: Path) -> bool:
    if rec.get("status") != "ok":
        return False
    if rec.get("config_signature") != config["config_signature"]:
        return False
    if rec.get("variants_requested") != config["variants"]:
        return False
    if rec.get("conditions_requested") != config["conditions"]:
        return False
    for variant in config["variants"]:
        for cond in config["conditions"]:
            item = rec.get("variants", {}).get(variant, {})
            if cond not in item.get("scores", {}):
                return False
            if cond not in item.get("quality_end_to_end", {}):
                return False
            audio = item.get("audio", {}).get(cond)
            if config["save_audio"] == "all" and not audio:
                return False
            if audio and not (out / audio["path"]).exists():
                return False
    return True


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


def csv_row(sample: dict, variant: str, cond: str, item: dict) -> dict:
    s = item["scores"][cond]
    q = item["quality_end_to_end"][cond]
    qc = (item["quality_vs_attacked_clean"].get(cond)
          if variant != "clean" and cond != "NA" else None)
    attack = item["attack_meta"][cond]
    return {
        "sample_id": sample["id"],
        "speaker_id": sample["speaker_id"],
        "gender": sample["gender"],
        "duration_sec": sample["duration_sec"],
        "variant": variant,
        "variant_role": ROLE[variant],
        "condition": cond,
        "is_watermarked": variant != "clean",
        "contains_A": "A" in CONTAINS[variant],
        "contains_A_T": "A_T" in CONTAINS[variant],
        "contains_P": "P" in CONTAINS[variant],
        "primary_channels": PRIMARY[variant],
        "A": s["A"],
        "A_T": s["A_T"],
        "P": s["P"],
        "P_rounded": s["P_rounded"],
        "A_bit_acc": s["A_bit_acc"],
        "A_T_bit_acc": s["A_T_bit_acc"],
        "A_windows": s["A_windows"],
        "A_T_windows": s["A_T_windows"],
        **flatten_quality("", q),
        "vs_attacked_clean_snr_db": qc["snr_db"] if qc else None,
        "vs_attacked_clean_pesq_wb": qc.get("pesq_wb") if qc else None,
        "vs_attacked_clean_stoi": qc.get("stoi") if qc else None,
        "attack_bytes": attack.get("bytes"),
        "attack_bitrate_kbps": attack.get("approx_bitrate_kbps"),
        "attack_seconds": attack.get("attack_seconds"),
        "score_seconds": attack.get("score_seconds"),
        "quality_seconds": attack.get("quality_seconds"),
    }


def rows_from_record(rec: dict) -> list[dict]:
    rows = []
    for variant in rec["variants_requested"]:
        item = rec["variants"][variant]
        for cond in rec["conditions_requested"]:
            rows.append(csv_row(rec["sample"], variant, cond, item))
    return rows


def save_wave(path: Path, wave: torch.Tensor, out: Path) -> dict:
    info = C.save_float(path, wave)
    info["path"] = str(path.relative_to(out))
    return info


def process_sample(models: C.Models, sample: dict, config: dict,
                   out: Path, threads: int) -> dict:
    sample_started = time.time()
    safe_id = sample["id"].replace(":", "_")
    rec = {
        "schema": SCHEMA,
        "status": "running",
        "config_signature": config["config_signature"],
        "variants_requested": config["variants"],
        "conditions_requested": config["conditions"],
        "sample": sample,
        "started_at": utc_now(),
        "save_audio": config["save_audio"],
        "timing": {},
        "variants": {},
    }

    x = C.load_wave(Path(sample["wav_path"]))
    if not torch.isfinite(x).all():
        raise RuntimeError("input contains non-finite samples")
    rec["n_samples"] = int(x.shape[-1])

    t0 = time.time()
    residuals = C.make_residuals(models, x)
    rec["timing"]["residuals_seconds"] = round(time.time() - t0, 4)
    rec["residual_power"] = residuals["residual_power"]

    t0 = time.time()
    built = C.build_variants(models, x, residuals)
    rec["timing"]["build_variants_seconds"] = round(time.time() - t0, 4)

    for variant in config["variants"]:
        if variant not in built:
            raise RuntimeError(f"variant not built: {variant}")
        wave = built[variant]["waveform"]
        if not torch.isfinite(wave).all():
            raise RuntimeError(f"non-finite waveform in variant {variant}")
        rec["variants"][variant] = {
            "identity": built[variant]["identity"],
            "waveform_sha256": tensor_sha256(wave),
            "diagnostics": built[variant].get("diagnostics"),
            "scores": {},
            "quality_end_to_end": {},
            "quality_vs_attacked_clean": {},
            "attack_meta": {},
            "audio": {},
        }

    sample_seed = ATTACK_SEED_BASE + int(sample.get("index", 0))
    for cond in config["conditions"]:
        log(f"  [{sample['id']}] condition {cond}", config.get("log_path"))
        t_cond = time.time()
        attacked: dict[str, torch.Tensor] = {}
        # Clean control is attacked first so it can be the reference for every
        # watermarked variant under the same condition.
        order = ["clean"] + [v for v in config["variants"] if v != "clean"]
        for variant in order:
            if variant not in config["variants"]:
                continue
            wave = built[variant]["waveform"]
            t0 = time.time()
            att, meta = C.attack(wave, cond, seed=sample_seed)
            attack_s = time.time() - t0
            if not torch.isfinite(att).all():
                raise RuntimeError(f"non-finite attacked audio: {variant}/{cond}")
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
                **meta,
                "seed": sample_seed if cond == "GN20" else None,
                "attack_seconds": round(attack_s, 4),
                "score_seconds": round(score_s, 4),
                "quality_seconds": round(quality_s, 4),
            }

            if cond != "NA" and variant != "clean":
                t0 = time.time()
                qc = C.quality(attacked["clean"], att)
                item["quality_vs_attacked_clean"][cond] = qc
                item["attack_meta"][cond]["quality_vs_clean_seconds"] = round(
                    time.time() - t0, 4)

            if config["save_audio"] == "all":
                path = out / "samples" / safe_id / "audio" / variant / f"{cond}.wav"
                item["audio"][cond] = save_wave(path, att, out)
            else:
                item["audio"][cond] = None

        rec["timing"].setdefault("condition_seconds", {})[cond] = round(
            time.time() - t_cond, 4)

    rec["timing"]["sample_total_seconds"] = round(time.time() - sample_started, 4)
    rec["finished_at"] = utc_now()
    rec["status"] = "ok"
    return rec


def write_per_sample_csv(rec: dict, out: Path) -> Path:
    path = out / "samples" / rec["sample"]["id"].replace(":", "_") / "metrics.csv"
    rows = rows_from_record(rec)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def collect_records(out: Path, samples: list[dict], config: dict) -> list[dict]:
    records = []
    for sample in samples:
        path = record_path(out, sample)
        if not path.exists():
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        if rec.get("config_signature") != config["config_signature"]:
            continue
        if rec.get("status") != "ok":
            continue
        records.append(rec)
    return records


def write_global_outputs(out: Path, samples: list[dict], config: dict,
                         failures: list[dict], started: float) -> dict:
    records = collect_records(out, samples, config)
    rows = []
    for rec in records:
        rows.extend(rows_from_record(rec))
    metrics_path = out / "metrics.csv"
    with metrics_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    complete_ids = {rec["sample"]["id"] for rec in records}
    missing = [s["id"] for s in samples if s["id"] not in complete_ids]
    run = {
        "schema": SCHEMA + ".run",
        "generated_at": utc_now(),
        "config_signature": config["config_signature"],
        "config_path": str((out / "config.json").relative_to(out)),
        "counts": {
            "samples_requested": len(samples),
            "samples_ok": len(records),
            "samples_missing_or_failed": len(missing),
            "variants": len(config["variants"]),
            "conditions": len(config["conditions"]),
            "rows": len(rows),
        },
        "complete_sample_ids": [s["id"] for s in samples if s["id"] in complete_ids],
        "missing_sample_ids": missing,
        "failures": failures,
        "timing": {
            "elapsed_seconds": round(time.time() - started, 4),
            "sample_seconds_total": round(sum(
                rec["timing"].get("sample_total_seconds", 0.0) for rec in records), 4),
            "sample_seconds_mean": round(
                sum(rec["timing"].get("sample_total_seconds", 0.0) for rec in records)
                / max(len(records), 1), 4),
        },
        "final_success": len(missing) == 0,
        "notes": [
            "No threshold is applied; no TPR/FPR is computed.",
            "A_T payload is known near-random; see docs/bench/AT_PAYLOAD_DIAGNOSIS.md.",
            "PA_TFM default is an independent implementation and is detection-failed; see docs/bench/PATFM_DIAGNOSIS.md.",
            "MaskNet_AT_P is the historical router, not paper MaskNet.",
        ],
    }
    write_json_atomic(out / "run.json", run)
    return run


def write_checksums(out: Path) -> Path:
    path = out / "checksums.sha256"
    entries = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.resolve() == path.resolve():
            continue
        entries.append(f"{sha256_file(p)}  {p.relative_to(out)}")
    path.write_text("\n".join(entries) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-audio", choices=["all", "none"], default="all")
    args = parser.parse_args()

    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")
    unknown = set(args.conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions: {sorted(unknown)}")
    if "NA" not in args.conditions:
        raise SystemExit("NA must be included as the clean reference condition")
    if "clean" not in args.variants:
        raise SystemExit("clean must be included as the attacked-clean control")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run.log"
    started = time.time()
    samples = load_manifest_samples(args.ids)
    for index, sample in enumerate(samples):
        sample["index"] = index
    env = run_smoke.environment()
    config = build_config(args, samples, env)
    config["log_path"] = log_path
    config_path = out / "config.json"
    config_exists = config_path.exists()
    if config_exists:
        old = json.loads(config_path.read_text())
        if old.get("config_signature") != config["config_signature"]:
            log("ERROR: output directory has a different config signature; "
                "use a new directory instead of mixing runs", log_path)
            return 2
        config = old
        config["log_path"] = log_path

    log(f"run config signature {config['config_signature']}", log_path)
    log(f"samples={len(samples)} variants={len(args.variants)} "
        f"conditions={len(args.conditions)} save_audio={args.save_audio}", log_path)

    # Validate existing records before doing any expensive work or writing a
    # new config into a directory that belongs to another run.
    mismatched = []
    for sample in samples:
        path = record_path(out, sample)
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        if rec.get("config_signature") != config["config_signature"]:
            mismatched.append(str(path))
    if mismatched:
        log(f"ERROR: {len(mismatched)} existing records have a different signature; "
            "use a new output directory", log_path)
        return 2
    if not config_exists:
        write_json_atomic(config_path, {k: v for k, v in config.items()
                                        if k != "log_path"})

    pending = []
    skipped = 0
    for sample in samples:
        path = record_path(out, sample)
        if not args.force and path.exists():
            rec = json.loads(path.read_text())
            if record_complete(rec, config, out):
                skipped += 1
                log(f"[skip] {sample['id']} complete", log_path)
                continue
        pending.append(sample)
    log(f"pending={len(pending)} skipped={skipped}", log_path)

    failures: list[dict] = []
    models = None
    if pending:
        try:
            log("[load] models", log_path)
            models = C.load_models(load_mask=True, threads=args.threads)
            log(f"[load] {models.load_seconds}s", log_path)
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"[fatal] model load failed: {exc}", log_path)
            for sample in pending:
                failures.append({"sample_id": sample["id"],
                                 "error": f"model load: {type(exc).__name__}: {exc}",
                                 "traceback": tb})
                rec = {
                    "schema": SCHEMA,
                    "status": "failed",
                    "config_signature": config["config_signature"],
                    "variants_requested": config["variants"],
                    "conditions_requested": config["conditions"],
                    "sample": sample,
                    "started_at": utc_now(),
                    "finished_at": utc_now(),
                    "error": f"model load: {type(exc).__name__}: {exc}",
                    "traceback": tb,
                }
                write_json_atomic(record_path(out, sample), rec)
            run = write_global_outputs(out, samples, config, failures, started)
            log(f"[summary] ok={run['counts']['samples_ok']} "
                f"failed={run['counts']['samples_missing_or_failed']}", log_path)
            write_checksums(out)
            return 1

    for pos, sample in enumerate(pending):
        log(f"[sample {pos + 1}/{len(pending)}] {sample['id']} "
            f"{sample['duration_sec']}s {sample['gender']}", log_path)
        rec = None
        try:
            rec = process_sample(models, sample, config, out, args.threads)
            write_json_atomic(record_path(out, sample), rec)
            write_per_sample_csv(rec, out)
            log(f"  [ok] {rec['timing']['sample_total_seconds']:.1f}s", log_path)
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"  [fail] {type(exc).__name__}: {exc}", log_path)
            failures.append({"sample_id": sample["id"],
                             "error": f"{type(exc).__name__}: {exc}",
                             "traceback": tb})
            failed = rec if rec is not None else {
                "schema": SCHEMA,
                "config_signature": config["config_signature"],
                "variants_requested": config["variants"],
                "conditions_requested": config["conditions"],
                "sample": sample,
                "started_at": utc_now(),
            }
            failed["status"] = "failed"
            failed["finished_at"] = utc_now()
            failed["error"] = f"{type(exc).__name__}: {exc}"
            failed["traceback"] = tb
            write_json_atomic(record_path(out, sample), failed)
        # Refresh the global views after each sample so an interrupted run is
        # still inspectable.
        try:
            write_global_outputs(out, samples, config, failures, started)
        except Exception as exc:
            log(f"  [warn] global output refresh failed: {exc}", log_path)

    run = write_global_outputs(out, samples, config, failures, started)
    log(f"[summary] ok={run['counts']['samples_ok']}/{len(samples)} "
        f"failed={run['counts']['samples_missing_or_failed']} "
        f"rows={run['counts']['rows']} elapsed={run['timing']['elapsed_seconds']:.1f}s",
        log_path)
    write_checksums(out)
    print(f"[out] {out}", flush=True)
    return 0 if run["counts"]["samples_missing_or_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())