#!/usr/bin/env python3
"""A045-GN20-CONF-1: targeted PerTh + GN20 threshold-transfer confirmation.

Stages
------
audit    : verify split separation, hashes, Pilot threshold provenance and
           formal30 positive-audio integrity. Never scores the test set.
fit      : refit frozen thresholds from Pilot calibration records only,
           verify they reproduce the pre-registered Pilot values, then write
           frozen_thresholds.json. Never scores the test set.
evaluate : score the full 30-positive / 100-negative test set under Clean and
           GN20 using the frozen thresholds; resumable JSONL output.
analyze  : compute metrics, confidence intervals, ROC, figures, cases, CSV.

This script does not train, modify weights, or touch A095.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import run_calibration as R  # noqa: E402

MANIFEST = REPO / "data/bench/manifest.json"
PILOT = REPO / "evidence/bench/calibration_pilot"
PILOT_RECORDS = PILOT / "records.jsonl"
PILOT_THRESHOLDS = PILOT / "thresholds.json"
PILOT_META = PILOT / "collect_meta.json"
FORMAL = REPO / "evidence/bench/formal30"
FORMAL_CONFIG = FORMAL / "config.json"
DESIGN = REPO / "docs/bench/GN20_CONFIRMATION_DESIGN.md"
DEFAULT_OUT = REPO / "evidence/bench/gn20_confirmation"

ALPHA = 0.01
BASE_SEED = 20261121
NEG_SEED_OFFSET = 1000
CONDITIONS = ["NA", "GN20"]
METHODS = {"P": ("P",), "Parallel_A_P": ("A", "P")}
EXPECTED = {
    "P": {"clean": 0.6453455090522767, "gn20": 0.08866347372531892},
    "Parallel_A_P": {
        "clean": {"A": 0.03156895190477372, "P": 0.6453455090522767},
        "gn20": {"A": 0.012509759515523912, "P": 0.08866347372531892},
    },
}
N_BOOT = 5000
BOOT_SEED = 20261122


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return C.sha256_file(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"bad JSONL {path}:{lineno}: {exc}") from exc
    return out


def append_jsonl(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
        fh.flush()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for row in rows:
            wr.writerow(row)


def tensor_sha256(t) -> str:
    import hashlib
    a = t.detach().cpu().numpy().astype(np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()


def manifest_samples() -> tuple[list[dict], list[dict], list[dict], dict]:
    data = read_json(MANIFEST)
    return (
        data["samples"]["test"],
        data["samples"]["test_negative"],
        data["samples"]["calibration_negative"],
        data,
    )


def pilot_split() -> dict:
    meta = read_json(PILOT_META)
    return meta["samples"]


def formal_index() -> dict[str, dict]:
    cfg = read_json(FORMAL_CONFIG)
    out = {}
    for i, uid in enumerate(cfg["ids"]):
        utt = uid.split(":", 1)[1]
        sample_dir = FORMAL / "samples" / f"test_{utt}"
        rec_path = sample_dir / "record.json"
        if not rec_path.exists():
            raise SystemExit(f"missing formal30 record: {rec_path}")
        rec = read_json(rec_path)
        if rec["sample"]["id"] != uid:
            raise SystemExit(f"formal30 id mismatch: {uid} vs {rec['sample']['id']}")
        out[uid] = {"index": i, "sample_dir": sample_dir, "record": rec}
    return out


# ---------------------------------------------------------------- audit

def audit(args: argparse.Namespace, outdir: Path) -> None:
    test, test_neg, cal_neg, manifest = manifest_samples()
    counts = {
        "test_positives": len(test),
        "test_negatives": len(test_neg),
        "calibration_negatives": len(cal_neg),
    }
    if counts != {"test_positives": 30, "test_negatives": 100,
                  "calibration_negatives": 300}:
        raise SystemExit(f"unexpected manifest counts: {counts}")

    speakers = {
        "test": {r["speaker_id"] for r in test},
        "test_negative": {r["speaker_id"] for r in test_neg},
        "calibration": {r["speaker_id"] for r in cal_neg},
    }
    if len(speakers["test"]) != 10:
        raise SystemExit(f"expected 10 test speakers, got {len(speakers['test'])}")
    if len(speakers["calibration"]) != 30:
        raise SystemExit(
            f"expected 30 calibration speakers, got {len(speakers['calibration'])}")
    if speakers["test"] != speakers["test_negative"]:
        raise SystemExit("test positive/negative speaker sets differ")
    if speakers["test"] & speakers["calibration"]:
        raise SystemExit("test/calibration speakers overlap")

    ids = {
        "test": {r["id"] for r in test},
        "test_negative": {r["id"] for r in test_neg},
        "calibration": {r["id"] for r in cal_neg},
    }
    if ids["test"] & ids["test_negative"] or ids["test"] & ids["calibration"] \
            or ids["test_negative"] & ids["calibration"]:
        raise SystemExit("utterance IDs overlap across splits")

    hashes_ok = {}
    audio_hashes = {}
    for name, rows in (("test", test), ("test_negative", test_neg),
                       ("calibration", cal_neg)):
        ok = True
        hashes = set()
        for row in rows:
            actual = sha256_file(Path(row["wav_path"]))
            if actual != row["wav_sha256"]:
                ok = False
            hashes.add(actual)
        hashes_ok[name] = ok
        audio_hashes[name] = hashes
        if not ok:
            raise SystemExit(f"{name} source audio hash mismatch")
    if audio_hashes["test"] & audio_hashes["test_negative"] or \
            audio_hashes["test"] & audio_hashes["calibration"] or \
            audio_hashes["test_negative"] & audio_hashes["calibration"]:
        raise SystemExit("identical source audio across splits")

    pmeta = pilot_split()
    pilot_test_pos = set(pmeta["test_pos"])
    pilot_test_neg = set(pmeta["test_neg"])
    pilot_cal = set(pmeta["cal"])
    if not pilot_cal <= ids["calibration"]:
        raise SystemExit("pilot calibration IDs not in manifest calibration pool")
    if not pilot_test_pos <= ids["test"]:
        raise SystemExit("pilot test positives not in manifest test set")
    if not pilot_test_neg <= ids["test_negative"]:
        raise SystemExit("pilot test negatives not in manifest negative pool")
    if pilot_cal & (pilot_test_pos | pilot_test_neg):
        raise SystemExit("pilot calibration/test IDs overlap")

    pth = read_json(PILOT_THRESHOLDS)
    if pth["config"].get("test_used_for_thresholds") is not False:
        raise SystemExit("pilot threshold provenance does not assert no test fitting")
    pilot_thresholds = {
        "P": {
            "clean": pth["thresholds"]["empirical"]["P"]["thresholds"][0],
            "gn20": pth["thresholds"]["oracle"]["GN20"]["P"]["thresholds"][0],
        },
        "Parallel_A_P": {
            "clean": pth["thresholds"]["empirical"]["Parallel_A_P"]["thresholds"],
            "gn20": pth["thresholds"]["oracle"]["GN20"]["Parallel_A_P"]["thresholds"],
        },
    }
    for method in ("P", "Parallel_A_P"):
        exp = EXPECTED[method]
        if method == "P":
            same = (abs(pilot_thresholds[method]["clean"] - exp["clean"]) <= 1e-12
                    and abs(pilot_thresholds[method]["gn20"] - exp["gn20"]) <= 1e-12)
        else:
            same = (
                np.allclose(pilot_thresholds[method]["clean"],
                            [exp["clean"]["A"], exp["clean"]["P"]], atol=1e-12)
                and np.allclose(pilot_thresholds[method]["gn20"],
                                [exp["gn20"]["A"], exp["gn20"]["P"]], atol=1e-12))
        if not same:
            raise SystemExit(f"pilot threshold values changed for {method}")

    fmap = formal_index()
    formal_ids = set(fmap)
    if formal_ids != ids["test"]:
        raise SystemExit("formal30 positive IDs do not match manifest test set")

    formal_ok = True
    formal_checks = []
    for uid, info in fmap.items():
        rec = info["record"]
        row = next(r for r in test if r["id"] == uid)
        if rec["sample"]["wav_sha256"] != row["wav_sha256"]:
            formal_ok = False
        for method in ("P", "Parallel_A_P"):
            for cond in CONDITIONS:
                item = rec["variants"][method]
                audio = item["audio"][cond]
                # audio["path"] is relative to the formal30 root.
                path = FORMAL / audio["path"]
                if not path.exists():
                    formal_ok = False
                    formal_checks.append({"id": uid, "method": method,
                                          "condition": cond, "error": "missing"})
                    continue
                actual = sha256_file(path)
                if actual != audio["sha256"]:
                    formal_ok = False
                    formal_checks.append({"id": uid, "method": method,
                                          "condition": cond, "error": "hash"})
                seed = item["attack_meta"][cond].get("seed")
                if cond == "GN20" and seed != BASE_SEED + info["index"]:
                    formal_ok = False
                    formal_checks.append({"id": uid, "method": method,
                                          "condition": cond,
                                          "error": f"seed {seed}"})
    if not formal_ok:
        raise SystemExit(f"formal30 audio/seed integrity failures: {formal_checks[:6]}")

    audit_doc = {
        "schema": "a045.gn20_confirmation.audit.v1",
        "experiment_id": "A045-GN20-CONF-1",
        "generated_at": utc_now(),
        "design": str(DESIGN.relative_to(REPO)),
        "design_sha256": sha256_file(DESIGN),
        "manifest_sha256": sha256_file(MANIFEST),
        "pilot_records_sha256": sha256_file(PILOT_RECORDS),
        "pilot_thresholds_sha256": sha256_file(PILOT_THRESHOLDS),
        "pilot_meta_sha256": sha256_file(PILOT_META),
        "formal30_config_sha256": sha256_file(FORMAL_CONFIG),
        "counts": counts,
        "speakers": {k: sorted(v) for k, v in speakers.items()},
        "utterance_overlap": {
            "test_pos_vs_neg": len(ids["test"] & ids["test_negative"]),
            "test_pos_vs_cal": len(ids["test"] & ids["calibration"]),
            "test_neg_vs_cal": len(ids["test_negative"] & ids["calibration"]),
        },
        "speaker_overlap": {
            "test_vs_cal": len(speakers["test"] & speakers["calibration"]),
        },
        "source_audio_hash_overlap": {
            "test_pos_vs_neg": len(audio_hashes["test"] & audio_hashes["test_negative"]),
            "test_pos_vs_cal": len(audio_hashes["test"] & audio_hashes["calibration"]),
            "test_neg_vs_cal": len(audio_hashes["test_negative"] & audio_hashes["calibration"]),
        },
        "pilot_overlap": {
            "calibration_ids": sorted(pilot_cal),
            "test_positive_ids": sorted(pilot_test_pos),
            "test_negative_ids": sorted(pilot_test_neg),
            "test_pos_seen": len(pilot_test_pos),
            "test_neg_seen": len(pilot_test_neg),
            "test_pos_unseen": len(ids["test"] - pilot_test_pos),
            "test_neg_unseen": len(ids["test_negative"] - pilot_test_neg),
        },
        "pilot_threshold_provenance": {
            "test_used_for_thresholds": False,
            "values": pilot_thresholds,
        },
        "formal30_positive_audio": {
            "ids_checked": len(fmap),
            "all_present_and_hash_ok": formal_ok,
            "gn20_seed_policy": f"{BASE_SEED} + formal30 sample_index",
            "failures": formal_checks,
        },
        "all_checks_passed": True,
        "notes": [
            "The 10 pilot test positives and 20 pilot test negatives are included "
            "in the full 30/100 confirmation set but were never used for threshold fitting.",
            "Pilot-unseen subset (20 positives / 80 negatives) is reported as a sensitivity analysis.",
            "No test audio or test score was used to fit thresholds.",
        ],
    }
    write_json(outdir / "split_audit.json", audit_doc)
    print(json.dumps({
        "audit": "passed",
        "counts": counts,
        "pilot_overlap": audit_doc["pilot_overlap"],
        "formal30_ids": len(fmap),
    }, ensure_ascii=False, indent=2), flush=True)


# ---------------------------------------------------------------- fit

def load_pilot_calibration() -> tuple[dict, dict]:
    rows = read_jsonl(PILOT_RECORDS)
    pmeta = pilot_split()
    cal_ids = set(pmeta["cal"])
    cal_rows = [r for r in rows if r.get("split") == "cal"
                and r.get("id") in cal_ids and r.get("condition") in CONDITIONS]
    groups = defaultdict(list)
    for r in cal_rows:
        cond = r["condition"]
        if r["role"] == "negative":
            groups[("negative", cond)].append(r)
        elif r["role"] == "positive" and r.get("method") in METHODS:
            groups[(r["method"], cond)].append(r)
    for cond in CONDITIONS:
        if len(groups[("negative", cond)]) != 30:
            raise SystemExit(f"expected 30 calibration negatives for {cond}")
        for method in METHODS:
            if len(groups[(method, cond)]) != 30:
                raise SystemExit(
                    f"expected 30 calibration positives for {method}/{cond}")
    cal_ids_pos = {r["id"] for r in groups[("P", "NA")]}
    cal_ids_neg = {r["id"] for r in groups[("negative", "NA")]}
    if cal_ids_pos != cal_ids_neg or cal_ids_pos != cal_ids:
        raise SystemExit("calibration positive/negative IDs do not match pilot calibration IDs")
    return groups, cal_ids


def fit(args: argparse.Namespace, outdir: Path) -> None:
    audit_path = outdir / "split_audit.json"
    if not audit_path.exists():
        raise SystemExit("run audit first")
    audit_doc = read_json(audit_path)
    if not audit_doc.get("all_checks_passed"):
        raise SystemExit("audit did not pass")
    if sha256_file(DESIGN) != audit_doc["design_sha256"]:
        raise SystemExit("design changed after audit; rerun audit")

    groups, cal_ids = load_pilot_calibration()
    fitted = {}
    reproduction = {}
    for method, channels in METHODS.items():
        fitted[method] = {}
        reproduction[method] = {}
        for cond, label in (("NA", "clean"), ("GN20", "gn20")):
            fit_doc = R.fit_thresholds(
                groups[("negative", cond)], groups[(method, cond)],
                channels, ALPHA, False, 400)
            if not fit_doc.get("feasible"):
                raise SystemExit(f"no feasible threshold for {method}/{cond}")
            fitted[method][label] = fit_doc
            exp = EXPECTED[method][label]
            if method == "P":
                got = fit_doc["thresholds"][0]
                same = abs(got - exp) <= 1e-12
            else:
                got = fit_doc["thresholds"]
                same = np.allclose(got, [exp["A"], exp["P"]], atol=1e-12)
            reproduction[method][label] = {
                "reproduced": bool(same),
                "expected": exp,
                "fitted": got,
            }
            if not same:
                raise SystemExit(
                    f"threshold reproduction failed for {method}/{label}: "
                    f"expected {exp}, got {got}")

    pth = read_json(PILOT_THRESHOLDS)
    frozen = {
        "schema": "a045.gn20_confirmation.thresholds.v1",
        "experiment_id": "A045-GN20-CONF-1",
        "created_at": utc_now(),
        "design": str(DESIGN.relative_to(REPO)),
        "design_sha256": sha256_file(DESIGN),
        "alpha": ALPHA,
        "rule": (
            "Fit on calibration speakers only: maximize calibration TPR subject to "
            "empirical calibration FPR <= alpha; ties by lower FPR then larger threshold. "
            "No test record or test score is read during fit."
        ),
        "test_used_for_fit": False,
        "calibration": {
            "n_clips": len(cal_ids),
            "n_positive": 30,
            "n_negative": 30,
            "ids": sorted(cal_ids),
        },
        "thresholds": {
            method: {
                label: {
                    "channels": list(METHODS[method]),
                    "values": dict(zip(METHODS[method], fitted[method][label]["thresholds"])),
                    "cal_tpr": fitted[method][label]["cal_tpr"],
                    "cal_fpr": fitted[method][label]["cal_fpr"],
                    "cal_fp": fitted[method][label]["cal_fp"],
                    "cal_n_neg": fitted[method][label]["cal_n_neg"],
                    "cal_n_pos": fitted[method][label]["cal_n_pos"],
                }
                for label in ("clean", "gn20")
            }
            for method in METHODS
        },
        "reproduction_check": reproduction,
        "pilot_thresholds": {
            "P": {
                "clean": pth["thresholds"]["empirical"]["P"]["thresholds"][0],
                "gn20": pth["thresholds"]["oracle"]["GN20"]["P"]["thresholds"][0],
            },
            "Parallel_A_P": {
                "clean": pth["thresholds"]["empirical"]["Parallel_A_P"]["thresholds"],
                "gn20": pth["thresholds"]["oracle"]["GN20"]["Parallel_A_P"]["thresholds"],
            },
        },
        "inputs": {
            "manifest_sha256": sha256_file(MANIFEST),
            "pilot_records_sha256": sha256_file(PILOT_RECORDS),
            "pilot_thresholds_sha256": sha256_file(PILOT_THRESHOLDS),
            "pilot_meta_sha256": sha256_file(PILOT_META),
            "formal30_config_sha256": sha256_file(FORMAL_CONFIG),
        },
        "caveats": [
            "30 calibration negatives give a 0/30 one-sided 95% CP upper bound of 0.0950, "
            "so this calibration cannot certify a 1% FPR threshold.",
            "P is PerTh decoder confidence, not an independent detector.",
        ],
    }
    write_json(outdir / "frozen_thresholds.json", frozen)

    cal_rows = []
    for cond in CONDITIONS:
        for role, method in (("negative", None), ("positive", "P"),
                             ("positive", "Parallel_A_P")):
            key = ("negative", cond) if role == "negative" else (method, cond)
            for r in groups[key]:
                cal_rows.append({
                    "split": "cal", "role": role, "method": method or "",
                    "condition": cond, "id": r["id"],
                    "speaker_id": r["speaker_id"],
                    "P": r["scores"].get("P"),
                    "A": r["scores"].get("A"),
                    "A_T": r["scores"].get("A_T"),
                    "A_bit_acc": r["scores"].get("A_bit_acc"),
                })
    write_csv(outdir / "calibration_scores.csv", cal_rows,
              ["split", "role", "method", "condition", "id", "speaker_id",
               "P", "A", "A_T", "A_bit_acc"])
    print(json.dumps({
        "fit": "frozen",
        "thresholds": frozen["thresholds"],
        "reproduction": reproduction,
    }, ensure_ascii=False, indent=2), flush=True)


# ---------------------------------------------------------------- evaluate

def frozen_thresholds(outdir: Path) -> dict:
    path = outdir / "frozen_thresholds.json"
    if not path.exists():
        raise SystemExit("missing frozen_thresholds.json; run fit first")
    doc = read_json(path)
    if doc.get("test_used_for_fit") is not False:
        raise SystemExit("frozen threshold file does not assert test_used_for_fit=false")
    if sha256_file(DESIGN) != doc["design_sha256"]:
        raise SystemExit("design changed after threshold freeze")
    if sha256_file(MANIFEST) != doc["inputs"]["manifest_sha256"]:
        raise SystemExit("manifest changed after threshold freeze")
    for method, labels in EXPECTED.items():
        for label, exp in labels.items():
            values = doc["thresholds"][method][label]["values"]
            if method == "P":
                same = abs(values["P"] - exp) <= 1e-12
            else:
                same = (abs(values["A"] - exp["A"]) <= 1e-12
                        and abs(values["P"] - exp["P"]) <= 1e-12)
            if not same:
                raise SystemExit(f"frozen threshold mismatch for {method}/{label}")
    return doc


def score_one(models: C.Models, wave, wanted: tuple[str, ...]) -> dict:
    raw = C.score(models, wave)
    out = {"A": raw["A"], "P": raw["P"], "A_T": raw["A_T"],
           "A_bit_acc": raw["A_bit_acc"]}
    return {k: out[k] for k in wanted}


def verify_formal_score(scores: dict, expected: dict, uid: str,
                        method: str, cond: str) -> None:
    for channel in METHODS[method]:
        diff = abs(float(scores[channel]) - float(expected[channel]))
        if diff > 1e-6:
            raise SystemExit(
                f"formal30 score mismatch for {uid}/{method}/{cond}/"
                f"{channel}: got {scores[channel]}, expected {expected[channel]}")


def evaluate(args: argparse.Namespace, outdir: Path) -> None:
    frozen = frozen_thresholds(outdir)
    test, test_neg, _, _ = manifest_samples()
    pmeta = pilot_split()
    pilot_pos = set(pmeta["test_pos"])
    pilot_neg = set(pmeta["test_neg"])
    fmap = formal_index()

    config = {
        "schema": "a045.gn20_confirmation.evaluate.v1",
        "methods": list(METHODS),
        "conditions": CONDITIONS,
        "include_parallel": bool(args.include_parallel),
        "seed_policy": {
            "positive_base": BASE_SEED,
            "positive": f"{BASE_SEED} + formal30 sample_index",
            "negative": f"{BASE_SEED} + {NEG_SEED_OFFSET} + manifest_index",
        },
        "frozen_thresholds_sha256": sha256_file(outdir / "frozen_thresholds.json"),
        "manifest_sha256": sha256_file(MANIFEST),
        "formal30_config_sha256": sha256_file(FORMAL_CONFIG),
        "design_sha256": sha256_file(DESIGN),
        "test_used_for_fit": False,
    }
    import hashlib
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["config_hash"] = config_hash
    meta_path = outdir / "evaluate_meta.json"
    if meta_path.exists():
        old = read_json(meta_path)
        if old.get("config_hash") != config_hash:
            raise SystemExit("evaluate config differs from existing run; use a new --out")
    else:
        write_json(meta_path, config)

    out_path = outdir / "test_scores.jsonl"
    existing = {}
    for rec in read_jsonl(out_path):
        existing[rec["key"]] = rec
    print(f"[evaluate] existing records: {len(existing)}", flush=True)

    models = C.load_models(load_mask=False, threads=args.threads)
    started = time.time()
    total = len(test) + len(test_neg)
    done_items = 0

    def add(method: str, role: str, uid: str, speaker: int, gender: str,
            cond: str, scores: dict, audio_path: str | None,
            audio_sha256: str | None, attack_meta: dict | None,
            pilot_seen: bool, formal_expected: dict | None = None) -> None:
        key = f"{method}|{role}|{uid}|{cond}"
        if key in existing:
            return
        rec = {
            "key": key, "method": method, "role": role, "id": uid,
            "speaker_id": speaker, "gender": gender, "condition": cond,
            "pilot_seen": bool(pilot_seen), "scores": scores,
            "audio_path": audio_path, "audio_sha256": audio_sha256,
            "attack_meta": attack_meta or {"identity": True},
        }
        if formal_expected is not None:
            rec["formal30_expected"] = formal_expected
        append_jsonl(out_path, rec)
        existing[key] = rec

    for i, row in enumerate(test):
        uid = row["id"]
        info = fmap[uid]
        seed = BASE_SEED + info["index"]
        rec = info["record"]
        # The clean P/Parallel audio already contains the watermark.
        for method in METHODS:
            if method == "Parallel_A_P" and not args.include_parallel:
                continue
            item = rec["variants"][method]
            clean_audio = FORMAL / item["audio"]["NA"]["path"]
            clean_sha = item["audio"]["NA"]["sha256"]
            if sha256_file(clean_audio) != clean_sha:
                raise SystemExit(f"clean audio changed: {clean_audio}")
            x = C.load_wave(clean_audio)
            s_clean = score_one(models, x, METHODS[method])
            verify_formal_score(s_clean, item["scores"]["NA"], uid, method, "NA")
            add(method, "positive", uid, row["speaker_id"], row["gender"],
                "NA", s_clean, str(clean_audio.relative_to(REPO)), clean_sha,
                None, uid in pilot_pos,
                {"score": item["scores"]["NA"]})
            y, att_meta = C.attack(x, "GN20", seed=seed)
            gn_audio = FORMAL / item["audio"]["GN20"]["path"]
            gn_sha = item["audio"]["GN20"]["sha256"]
            if sha256_file(gn_audio) != gn_sha:
                raise SystemExit(f"GN20 audio changed: {gn_audio}")
            if tensor_sha256(y) != tensor_sha256(C.load_wave(gn_audio)):
                raise SystemExit(
                    f"GN20 regeneration mismatch for {uid}/{method}; seed policy not reproducible")
            s_gn = score_one(models, y, METHODS[method])
            verify_formal_score(s_gn, item["scores"]["GN20"], uid, method, "GN20")
            add(method, "positive", uid, row["speaker_id"], row["gender"],
                "GN20", s_gn, str(gn_audio.relative_to(REPO)), gn_sha,
                att_meta, uid in pilot_pos,
                {"score": item["scores"]["GN20"], "seed": seed})
        done_items += 1
        print(f"[evaluate] {done_items}/{total} positive {uid}", flush=True)

    for i, row in enumerate(test_neg):
        uid = row["id"]
        seed = BASE_SEED + NEG_SEED_OFFSET + i
        x = C.load_wave(Path(row["wav_path"]))
        # A true negative is the unwatermarked source clip for every method;
        # the Parallel control reuses the A/P scores from this same clean audio.
        wanted = ("A", "P") if args.include_parallel else ("P",)
        s_clean = score_one(models, x, wanted)
        add("P", "negative", uid, row["speaker_id"], row["gender"],
            "NA", {"P": s_clean["P"]}, row["wav_path"], row["wav_sha256"],
            None, uid in pilot_neg)
        y, att_meta = C.attack(x, "GN20", seed=seed)
        s_gn = score_one(models, y, wanted)
        add("P", "negative", uid, row["speaker_id"], row["gender"],
            "GN20", {"P": s_gn["P"]}, row["wav_path"], row["wav_sha256"],
            att_meta, uid in pilot_neg)
        if args.include_parallel:
            add("Parallel_A_P", "negative", uid, row["speaker_id"], row["gender"],
                "NA", s_clean, row["wav_path"], row["wav_sha256"], None,
                uid in pilot_neg)
            add("Parallel_A_P", "negative", uid, row["speaker_id"], row["gender"],
                "GN20", s_gn, row["wav_path"], row["wav_sha256"], att_meta,
                uid in pilot_neg)
        done_items += 1
        print(f"[evaluate] {done_items}/{total} negative {uid}", flush=True)

    records = read_jsonl(out_path)
    print(f"[evaluate] finished in {time.time() - started:.1f}s; "
          f"{len(records)} records", flush=True)


# ---------------------------------------------------------------- metrics

def wilson(k: int, n: int) -> list[float]:
    return R.wilson_ci(k, n)


def cluster_ci(records: list[dict], predicate, seed: int, n_boot: int = N_BOOT) -> list[float]:
    groups = defaultdict(list)
    for r in records:
        groups[r["speaker_id"]].append(r)
    sids = list(groups)
    if not sids:
        return [None, None]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(sids, size=len(sids), replace=True)
        sample = [r for sid in draw for r in groups[int(sid)]]
        vals.append(float(np.mean([predicate(r) for r in sample])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_delta_ci(pos: list[dict], neg: list[dict], pred_a, pred_b,
                    seed: int, n_boot: int = N_BOOT) -> dict:
    groups = defaultdict(list)
    for r in pos + neg:
        groups[r["speaker_id"]].append(r)
    sids = list(groups)
    rng = np.random.default_rng(seed)
    d_tpr, d_fpr = [], []
    for _ in range(n_boot):
        draw = rng.choice(sids, size=len(sids), replace=True)
        sample = [r for sid in draw for r in groups[int(sid)]]
        p = [r for r in sample if r["role"] == "positive"]
        n = [r for r in sample if r["role"] == "negative"]
        d_tpr.append(float(np.mean([pred_b(r) - pred_a(r) for r in p])))
        d_fpr.append(float(np.mean([pred_b(r) - pred_a(r) for r in n])))
    return {
        "d_tpr": float(np.mean([pred_b(r) - pred_a(r) for r in pos])),
        "d_fpr": float(np.mean([pred_b(r) - pred_a(r) for r in neg])),
        "d_tpr_cluster95": [float(np.percentile(d_tpr, 2.5)),
                            float(np.percentile(d_tpr, 97.5))],
        "d_fpr_cluster95": [float(np.percentile(d_fpr, 2.5)),
                            float(np.percentile(d_fpr, 97.5))],
    }


def decision_fn(method: str, values: dict):
    channels = METHODS[method]
    return lambda r: any(r["scores"][c] >= values[c] for c in channels)


def auc_mw(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def roc_points(pos: list[float], neg: list[float]) -> dict:
    thresholds = sorted(set(pos + neg), reverse=True)
    pts = [{"threshold": None, "fpr": 0.0, "tpr": 0.0}]
    for t in thresholds:
        tp = sum(1 for v in pos if v >= t)
        fp = sum(1 for v in neg if v >= t)
        pts.append({"threshold": float(t), "fpr": fp / len(neg),
                    "tpr": tp / len(pos)})
    pts.append({"threshold": None, "fpr": 1.0, "tpr": 1.0})
    # Deduplicate identical points while preserving order.
    uniq = []
    for p in pts:
        if not uniq or (p["fpr"], p["tpr"]) != (uniq[-1]["fpr"], uniq[-1]["tpr"]):
            uniq.append(p)
    return {"points": uniq, "auc": auc_mw(pos, neg)}


def scenario(records: list[dict], method: str, condition: str,
             values: dict, label: str) -> dict:
    rows = [r for r in records if r["method"] == method and r["condition"] == condition]
    pos = [r for r in rows if r["role"] == "positive"]
    neg = [r for r in rows if r["role"] == "negative"]
    if not pos or not neg:
        raise SystemExit(f"missing records for scenario {label}")
    dec = decision_fn(method, values)
    tp = sum(dec(r) for r in pos)
    fp = sum(dec(r) for r in neg)
    tpr, fpr = tp / len(pos), fp / len(neg)
    pos_scores = [r["scores"]["P"] for r in pos]
    neg_scores = [r["scores"]["P"] for r in neg]
    stats = {
        "pos_mean": float(np.mean(pos_scores)),
        "pos_p10": float(np.percentile(pos_scores, 10)),
        "pos_p50": float(np.percentile(pos_scores, 50)),
        "pos_p90": float(np.percentile(pos_scores, 90)),
        "neg_mean": float(np.mean(neg_scores)),
        "neg_p50": float(np.percentile(neg_scores, 50)),
        "neg_p90": float(np.percentile(neg_scores, 90)),
        "neg_max": float(np.max(neg_scores)),
    }
    return {
        "label": label, "method": method, "condition": condition,
        "thresholds": values, "n_pos": len(pos), "n_neg": len(neg),
        "tp": int(tp), "fp": int(fp), "tpr": tpr, "fpr": fpr,
        "tpr_wilson95": wilson(int(tp), len(pos)),
        "fpr_wilson95": wilson(int(fp), len(neg)),
        "tpr_cluster95": cluster_ci(pos, dec, BOOT_SEED + 1),
        "fpr_cluster95": cluster_ci(neg, dec, BOOT_SEED + 2),
        "score_stats": stats,
        "false_negative_ids": [r["id"] for r in pos if not dec(r)],
        "false_positive_ids": [r["id"] for r in neg if dec(r)],
        "roc": roc_points(pos_scores, neg_scores),
        "pos_speakers": len({r["speaker_id"] for r in pos}),
        "neg_speakers": len({r["speaker_id"] for r in neg}),
    }


def method_analysis(records: list[dict], method: str, thresholds: dict) -> dict:
    out = {}
    tau_clean = thresholds["clean"]["values"]
    tau_gn20 = thresholds["gn20"]["values"]
    specs = [
        ("C1", "clean_fixed_on_clean", "NA", tau_clean),
        ("C2", "clean_fixed_on_gn20", "GN20", tau_clean),
        ("C3", "gn20_calibrated_on_gn20", "GN20", tau_gn20),
        ("C4", "gn20_calibrated_on_clean", "NA", tau_gn20),
    ]
    for key, label, cond, tau in specs:
        out[key] = scenario(records, method, cond, tau, label)
    # Paired C3 - C2 on the same GN20 items.
    rows = [r for r in records if r["method"] == method and r["condition"] == "GN20"]
    pos = [r for r in rows if r["role"] == "positive"]
    neg = [r for r in rows if r["role"] == "negative"]
    a = decision_fn(method, tau_clean)
    b = decision_fn(method, tau_gn20)
    out["delta_gn20_cal_vs_clean_fixed"] = paired_delta_ci(
        pos, neg, a, b, BOOT_SEED + 3)
    out["delta_gn20_vs_clean_tpr"] = {
        "d_tpr": out["C2"]["tpr"] - out["C1"]["tpr"],
        "d_fpr": out["C2"]["fpr"] - out["C1"]["fpr"],
    }
    return out


def pilot_unseen(records: list[dict], method: str, thresholds: dict) -> dict:
    subset = [r for r in records if not r["pilot_seen"] and r["method"] == method]
    out = {"n_pos": len({r["id"] for r in subset if r["role"] == "positive"}),
           "n_neg": len({r["id"] for r in subset if r["role"] == "negative"})}
    for key, cond, label in (("C2", "GN20", "clean_fixed_on_gn20"),
                             ("C3", "GN20", "gn20_calibrated_on_gn20")):
        tau_key = "clean" if key == "C2" else "gn20"
        tau = thresholds[tau_key]["values"]
        out[key] = scenario(subset, method, cond, tau, label)
    return out


# ---------------------------------------------------------------- cases/figures

def select_cases(records: list[dict], thresholds: dict) -> list[dict]:
    tau_clean = thresholds["clean"]["values"]
    tau_gn20 = thresholds["gn20"]["values"]
    dec_clean = decision_fn("P", tau_clean)
    dec_gn20 = decision_fn("P", tau_gn20)
    rows = [r for r in records if r["method"] == "P" and r["condition"] == "GN20"]
    pos = [r for r in rows if r["role"] == "positive"]
    neg = [r for r in rows if r["role"] == "negative"]
    picked = []

    def add(category: str, r: dict) -> None:
        picked.append({
            "category": category, "role": r["role"], "id": r["id"],
            "speaker_id": r["speaker_id"], "score_P": r["scores"]["P"],
            "tau_clean": tau_clean.get("P", tau_clean),
            "tau_gn20": tau_gn20.get("P", tau_gn20),
            "decision_clean": bool(dec_clean(r)),
            "decision_gn20": bool(dec_gn20(r)),
            "pilot_seen": bool(r["pilot_seen"]),
            "seed": (r.get("attack_meta") or {}).get("seed"),
            "source_audio_path": r.get("audio_path"),
            "source_audio_sha256": r.get("audio_sha256"),
        })

    high = [r for r in sorted(pos, key=lambda x: -x["scores"]["P"]) if dec_clean(r)][:3]
    recovered = [r for r in sorted(pos, key=lambda x: -x["scores"]["P"])
                 if dec_gn20(r) and not dec_clean(r)][:3]
    near = [r for r in sorted(pos, key=lambda x: x["scores"]["P"]) if dec_gn20(r)][:1]
    failures = [r for r in sorted(pos, key=lambda x: x["scores"]["P"]) if not dec_gn20(r)][:3]
    fps = [r for r in sorted(neg, key=lambda x: -x["scores"]["P"]) if dec_gn20(r)][:3]
    for r in high:
        add("success_pass_both", r)
    for r in recovered:
        add("recovered_by_gn20_threshold", r)
    for r in near:
        if r["id"] not in {c["id"] for c in picked}:
            add("near_threshold_pass", r)
    for r in failures:
        add("failure_below_gn20_threshold", r)
    for r in fps:
        add("false_positive_gn20", r)
    for c in picked:
        c["case_audio_path"] = None
        c["case_audio_sha256"] = None
    return picked


def materialize_cases(cases: list[dict], outdir: Path) -> None:
    case_dir = outdir / "cases" / "audio"
    case_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        uid = c["id"].split(":", 1)[1]
        safe = uid.replace("/", "_")
        role = c["role"]
        src = c.get("source_audio_path")
        if not src:
            continue
        if role == "positive":
            base = REPO / src
        else:
            base = Path(src)
        if not base.exists():
            continue
        wave = C.load_wave(base)
        seed = c["seed"]
        if seed is None:
            seed = BASE_SEED
        y, meta = C.attack(wave, "GN20", seed=int(seed))
        path = case_dir / f"{role}_{safe}_GN20.wav"
        info = C.save_float(path, y)
        c["case_audio_path"] = str(path.relative_to(REPO))
        c["case_audio_sha256"] = info["sha256"]
        c["case_audio_attack_seed"] = int(seed)
        c["case_audio_clip_fraction"] = meta.get("clip_fraction")


def plot_figures(recs: list[dict], metrics: dict, outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    th = metrics["thresholds"]

    def ecdf(ax, vals, label, color):
        vals = np.sort(np.asarray(vals, dtype=float))
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.step(vals, y, where="post", label=f"{label} (n={len(vals)})", color=color)

    # Figure 1: score distributions (ECDF) for P, Clean and GN20.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cond, title in ((axes[0], "NA", "Clean"),
                            (axes[1], "GN20", "GN20 (20 dB)")):
        rows = [r for r in recs if r["method"] == "P" and r["condition"] == cond]
        pos = [r["scores"]["P"] for r in rows if r["role"] == "positive"]
        neg = [r["scores"]["P"] for r in rows if r["role"] == "negative"]
        ecdf(ax, pos, "positive", "#1f77b4")
        ecdf(ax, neg, "negative", "#d62728")
        ax.axvline(th["P"]["clean"]["values"]["P"], color="#1f77b4",
                   linestyle="--", linewidth=1.2, label="clean threshold")
        ax.axvline(th["P"]["gn20"]["values"]["P"], color="#d62728",
                   linestyle=":", linewidth=1.4, label="GN20 threshold")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("PerTh decoder confidence")
        ax.set_ylabel("ECDF")
        ax.set_title(f"PerTh P: {title}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(figdir / "fig1_score_ecdf.png", dpi=160)
    plt.close(fig)

    # Figure 2: P TPR/FPR by scenario with cluster CIs.
    keys = ["C1", "C2", "C3", "C4"]
    labels = ["Clean fixed\non Clean", "Clean fixed\non GN20",
              "GN20 cal.\non GN20", "GN20 cal.\non Clean"]
    m = metrics["main"]["P"]
    tpr = [m[k]["tpr"] for k in keys]
    fpr = [m[k]["fpr"] for k in keys]
    tpr_lo = [m[k]["tpr"] - m[k]["tpr_cluster95"][0] for k in keys]
    tpr_hi = [m[k]["tpr_cluster95"][1] - m[k]["tpr"] for k in keys]
    fpr_lo = [m[k]["fpr"] - m[k]["fpr_cluster95"][0] for k in keys]
    fpr_hi = [m[k]["fpr_cluster95"][1] - m[k]["fpr"] for k in keys]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    axes[0].bar(x, tpr, color="#1f77b4", alpha=0.85,
                yerr=[tpr_lo, tpr_hi], capsize=3)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("TPR")
    axes[0].set_title("PerTh P: TPR on final test")
    axes[1].bar(x, fpr, color="#d62728", alpha=0.85,
                yerr=[fpr_lo, fpr_hi], capsize=3)
    axes[1].set_ylim(0, max(0.1, max(fpr) * 1.6, 0.05))
    axes[1].set_ylabel("FPR")
    axes[1].set_title("PerTh P: FPR on final test")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        for xi, v in zip(x, tpr if ax is axes[0] else fpr):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "fig2_threshold_transfer.png", dpi=160)
    plt.close(fig)

    # Figure 3: ROC for P Clean and GN20.
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for cond, color, label in (("NA", "#1f77b4", "Clean"),
                               ("GN20", "#d62728", "GN20")):
        row = m["C1"] if cond == "NA" else m["C2"]
        pts = [(p["fpr"], p["tpr"]) for p in row["roc"]["points"]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=color, label=f"{label} (AUC={row['roc']['auc']:.4f})")
    ax.scatter([m["C1"]["fpr"]], [m["C1"]["tpr"]], color="#1f77b4",
               marker="o", s=50, zorder=5, label="C1 clean-fixed")
    ax.scatter([m["C2"]["fpr"]], [m["C2"]["tpr"]], color="#d62728",
               marker="o", s=50, zorder=5, label="C2 clean-fixed")
    ax.scatter([m["C3"]["fpr"]], [m["C3"]["tpr"]], color="#d62728",
               marker="*", s=140, zorder=6, label="C3 GN20-calibrated")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("PerTh P: ROC on final test")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(figdir / "fig3_roc_p.png", dpi=160)
    plt.close(fig)

    # Figure 4: paired positive scores, Clean vs GN20.
    rows = [r for r in recs if r["method"] == "P" and r["role"] == "positive"]
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["condition"]] = r["scores"]["P"]
    xs, ys, colors = [], [], []
    tc = th["P"]["clean"]["values"]["P"]
    tg = th["P"]["gn20"]["values"]["P"]
    counts = {"pass_both": 0, "recovered": 0, "fail_gn20": 0}
    for uid, d in by_id.items():
        if "NA" not in d or "GN20" not in d:
            continue
        clean_score, gn20_score = d["NA"], d["GN20"]
        xs.append(clean_score)
        ys.append(gn20_score)
        if gn20_score < tg:
            colors.append("#d62728")
            counts["fail_gn20"] += 1
        elif clean_score < tc:
            colors.append("#ff7f0e")
            counts["recovered"] += 1
        else:
            colors.append("#2ca02c")
            counts["pass_both"] += 1
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.scatter(xs, ys, c=colors, s=42, alpha=0.9, edgecolor="white", linewidth=0.4)
    ax.axvline(tc, color="#1f77b4", linestyle="--", linewidth=1.4,
               label="clean threshold")
    ax.axhline(tg, color="#d62728", linestyle=":", linewidth=1.6,
               label="GN20 threshold")
    lim = max(1.0, max(xs + ys) * 1.02)
    ax.plot([0, lim], [0, lim], color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Clean P score")
    ax.set_ylabel("GN20 P score")
    ax.set_title("PerTh positive scores: Clean vs GN20")
    ax.grid(alpha=0.25)
    handles, _ = ax.get_legend_handles_labels()
    extra = [
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#2ca02c",
                   markersize=8, label=f"pass both ({counts['pass_both']})"),
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#ff7f0e",
                   markersize=8, label=f"recovered ({counts['recovered']})"),
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#d62728",
                   markersize=8, label=f"fail GN20 ({counts['fail_gn20']})"),
    ]
    ax.legend(handles=handles + extra, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(figdir / "fig4_paired_scores.png", dpi=160)
    plt.close(fig)

    # Figure 5: Parallel control, same scenario framework.
    if "Parallel_A_P" in metrics.get("parallel", {}):
        pm = metrics["parallel"]["Parallel_A_P"]
        tpr = [pm[k]["tpr"] for k in keys]
        fpr = [pm[k]["fpr"] for k in keys]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
        axes[0].bar(x, tpr, color="#2ca02c", alpha=0.85)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("TPR")
        axes[0].set_title("Parallel_A_P: TPR (control)")
        axes[1].bar(x, fpr, color="#ff7f0e", alpha=0.85)
        axes[1].set_ylim(0, max(0.1, max(fpr) * 1.6, 0.05))
        axes[1].set_ylabel("FPR")
        axes[1].set_title("Parallel_A_P: FPR (control)")
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            vals = tpr if ax is axes[0] else fpr
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / "fig5_parallel_control.png", dpi=160)
        plt.close(fig)


# ---------------------------------------------------------------- analyze

def fmt_ci(pair) -> str:
    if not pair or pair[0] is None:
        return "n/a"
    return f"[{pair[0]:.3f}, {pair[1]:.3f}]"


def write_test_csv(outdir: Path, records: list[dict], thresholds: dict) -> None:
    rows = []
    for r in sorted(records, key=lambda x: (x["method"], x["role"],
                                            x["condition"], x["id"])):
        method = r["method"]
        values_clean = thresholds[method]["clean"]["values"]
        values_gn20 = thresholds[method]["gn20"]["values"]
        dec_clean = decision_fn(method, values_clean)
        dec_gn20 = decision_fn(method, values_gn20)
        rows.append({
            "method": method, "role": r["role"], "id": r["id"],
            "speaker_id": r["speaker_id"], "gender": r.get("gender"),
            "condition": r["condition"], "pilot_seen": r["pilot_seen"],
            "A": r["scores"].get("A"), "P": r["scores"].get("P"),
            "A_T": r["scores"].get("A_T"),
            "A_bit_acc": r["scores"].get("A_bit_acc"),
            "tau_clean_A": values_clean.get("A"),
            "tau_clean_P": values_clean.get("P"),
            "tau_gn20_A": values_gn20.get("A"),
            "tau_gn20_P": values_gn20.get("P"),
            "decision_clean": bool(dec_clean(r)),
            "decision_gn20": bool(dec_gn20(r)),
            "audio_path": r.get("audio_path"),
            "audio_sha256": r.get("audio_sha256"),
            "attack_seed": (r.get("attack_meta") or {}).get("seed"),
            "snr_db": (r.get("attack_meta") or {}).get("snr_db"),
            "clip_fraction": (r.get("attack_meta") or {}).get("clip_fraction"),
        })
    write_csv(outdir / "test_scores.csv", rows, [
        "method", "role", "id", "speaker_id", "gender", "condition",
        "pilot_seen", "A", "P", "A_T", "A_bit_acc",
        "tau_clean_A", "tau_clean_P", "tau_gn20_A", "tau_gn20_P",
        "decision_clean", "decision_gn20", "audio_path", "audio_sha256",
        "attack_seed", "snr_db", "clip_fraction",
    ])


def write_cases_csv(outdir: Path, cases: list[dict]) -> None:
    fields = [
        "category", "role", "id", "speaker_id", "score_P", "tau_clean",
        "tau_gn20", "decision_clean", "decision_gn20", "pilot_seen",
        "seed", "source_audio_path", "source_audio_sha256",
        "case_audio_path", "case_audio_sha256", "case_audio_attack_seed",
        "case_audio_clip_fraction",
    ]
    write_csv(outdir / "cases" / "cases.csv", cases, fields)


def analyze(args: argparse.Namespace, outdir: Path) -> None:
    frozen = frozen_thresholds(outdir)
    records = read_jsonl(outdir / "test_scores.jsonl")
    if not records:
        raise SystemExit("no test scores; run evaluate first")
    thresholds = frozen["thresholds"]
    methods = [m for m in METHODS if m == "P" or any(
        r["method"] == m for r in records)]
    main = {m: method_analysis(records, m, thresholds[m]) for m in methods}
    unseen = {m: pilot_unseen(records, m, thresholds[m]) for m in methods}
    cases = select_cases(records, thresholds["P"])
    materialize_cases(cases, outdir)
    write_test_csv(outdir, records, thresholds)
    write_cases_csv(outdir, cases)

    pmeta = pilot_split()
    test, test_neg, _, _ = manifest_samples()
    metrics = {
        "schema": "a045.gn20_confirmation.metrics.v1",
        "experiment_id": "A045-GN20-CONF-1",
        "generated_at": utc_now(),
        "design_sha256": sha256_file(DESIGN),
        "frozen_thresholds_sha256": sha256_file(outdir / "frozen_thresholds.json"),
        "test_scores_sha256": sha256_file(outdir / "test_scores.jsonl"),
        "alpha": ALPHA,
        "thresholds": thresholds,
        "data": {
            "test_positives": len(test),
            "test_negatives": len(test_neg),
            "test_speakers": len({r["speaker_id"] for r in test}),
            "calibration_positives": 30,
            "calibration_negatives": 30,
            "pilot_test_pos_seen": len(set(pmeta["test_pos"])),
            "pilot_test_neg_seen": len(set(pmeta["test_neg"])),
            "pilot_unseen_pos": len(set(r["id"] for r in test) - set(pmeta["test_pos"])),
            "pilot_unseen_neg": len(set(r["id"] for r in test_neg) - set(pmeta["test_neg"])),
        },
        "main": main,
        "pilot_unseen": unseen,
        "cases": cases,
        "caveats": [
            "This is a targeted confirmation, not a paper reproduction or deployment validation.",
            "P is PerTh decoder confidence, not an independent detector.",
            "30 calibration negatives cannot certify a 1% FPR threshold; the 0/30 one-sided 95% CP bound is 0.0950.",
            "100 test negatives cannot certify 1% FPR; 0/100 one-sided 95% CP bound is about 0.0295.",
            "The pilot test subset (10 positives, 20 negatives) is included in the full set but was not used for threshold fitting.",
            "Any TPR gain accompanied by FPR increase is an operating-point tradeoff, not a free improvement.",
            "GN20 is one fixed SNR-20 Gaussian-noise realization per item; no claim about other SNRs.",
        ],
    }
    if "Parallel_A_P" in methods:
        metrics["parallel"] = {"Parallel_A_P": main["Parallel_A_P"]}
    write_json(outdir / "metrics.json", metrics)
    plot_figures(records, metrics, outdir)
    write_analysis(outdir, metrics)
    print(json.dumps({
        "P": {k: {"tpr": main["P"][k]["tpr"], "fpr": main["P"][k]["fpr"],
                  "tp": main["P"][k]["tp"], "fp": main["P"][k]["fp"]}
              for k in ("C1", "C2", "C3", "C4")},
        "delta": main["P"]["delta_gn20_cal_vs_clean_fixed"],
        "pilot_unseen": {
            k: {"tpr": unseen["P"][k]["tpr"], "fpr": unseen["P"][k]["fpr"],
                "tp": unseen["P"][k]["tp"], "fp": unseen["P"][k]["fp"],
                "n_pos": unseen["P"][k]["n_pos"],
                "n_neg": unseen["P"][k]["n_neg"]}
            for k in ("C2", "C3")
        },
        "cases": len(cases),
    }, ensure_ascii=False, indent=2), flush=True)


def write_analysis(outdir: Path, m: dict) -> None:
    p = m["main"]["P"]
    pd = p["delta_gn20_cal_vs_clean_fixed"]
    lines = [
        "# PerTh + GN20 阈值迁移确认实验",
        "",
        f"- 生成时间：{m['generated_at']}",
        f"- 测试正例/负例：{m['data']['test_positives']} / {m['data']['test_negatives']}",
        f"- 测试说话人：{m['data']['test_speakers']}",
        f"- 校准正例/负例：{m['data']['calibration_positives']} / {m['data']['calibration_negatives']}",
        f"- Pilot 已见测试子集：{m['data']['pilot_test_pos_seen']} 正例 / "
        f"{m['data']['pilot_test_neg_seen']} 负例（未参与阈值拟合）",
        f"- Pilot 未见敏感性子集：{m['data']['pilot_unseen_pos']} 正例 / "
        f"{m['data']['pilot_unseen_neg']} 负例",
        "",
        "## 冻结阈值",
        "",
        "| 方法 | Clean 阈值 | GN20 阈值 |",
        "|---|---|---|",
    ]
    for method in ("P", "Parallel_A_P"):
        if method not in m["thresholds"]:
            continue
        c = m["thresholds"][method]["clean"]["values"]
        g = m["thresholds"][method]["gn20"]["values"]
        cs = " / ".join(f"{k}={v:.6f}" for k, v in c.items())
        gs = " / ".join(f"{k}={v:.6f}" for k, v in g.items())
        lines.append(f"| {method} | {cs} | {gs} |")
    lines += [
        "",
        "阈值仅由 30 个校准片段的 P（及 Parallel 对照）分数拟合；"
        "测试分数在阈值写入 `frozen_thresholds.json` 后才读取。",
        "",
        "## 主结果：PerTh P",
        "",
        "| 场景 | 阈值 | 条件 | TP/正例 | TPR (Wilson 95%) | FP/负例 | FPR (Wilson 95%) | TPR cluster 95% | FPR cluster 95% |",
        "|---|---|---|---:|---|---:|---|---|---|",
    ]
    for key, name in (("C1", "Clean fixed on Clean"),
                      ("C2", "Clean fixed on GN20"),
                      ("C3", "GN20 calibrated on GN20"),
                      ("C4", "GN20 calibrated on Clean")):
        r = p[key]
        lines.append(
            f"| {key} {name} | {r['thresholds']} | {r['condition']} | "
            f"{r['tp']}/{r['n_pos']} | {r['tpr']:.3f} {fmt_ci(r['tpr_wilson95'])} | "
            f"{r['fp']}/{r['n_neg']} | {r['fpr']:.3f} {fmt_ci(r['fpr_wilson95'])} | "
            f"{fmt_ci(r['tpr_cluster95'])} | {fmt_ci(r['fpr_cluster95'])} |")
    d = p["delta_gn20_cal_vs_clean_fixed"]
    lines += [
        "",
        "### 配对差：C3（GN20 校准）− C2（Clean 固定）",
        "",
        f"- ΔTPR = {d['d_tpr']:+.3f}，说话人 cluster 95% 区间 "
        f"{fmt_ci(d['d_tpr_cluster95'])}",
        f"- ΔFPR = {d['d_fpr']:+.3f}，说话人 cluster 95% 区间 "
        f"{fmt_ci(d['d_fpr_cluster95'])}",
        "",
        "若 ΔTPR 与 ΔFPR 同向上升，报告中必须表述为操作点代价，而不是无代价改进。",
        "",
        "## Pilot 未见子集（敏感性）",
        "",
        "| 场景 | TP/正例 | TPR | FP/负例 | FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, name in (("C2", "Clean fixed on GN20"),
                      ("C3", "GN20 calibrated on GN20")):
        r = m["pilot_unseen"]["P"][key]
        lines.append(
            f"| {name} | {r['tp']}/{r['n_pos']} | {r['tpr']:.3f} | "
            f"{r['fp']}/{r['n_neg']} | {r['fpr']:.3f} |")
    lines += [
        "",
        "## ROC / AUC（PerTh P）",
        "",
        "| 条件 | AUC | 说明 |",
        "|---|---:|---|",
        f"| Clean | {p['C1']['roc']['auc']:.4f} | C1 点位于该 ROC 上 |",
        f"| GN20 | {p['C2']['roc']['auc']:.4f} | C2/C3 点位于该 ROC 上 |",
        "",
        "## 分数分布统计（PerTh P）",
        "",
        "| 场景 | 正例 mean / p10 / p50 / p90 | 负例 mean / p50 / p90 / max |",
        "|---|---|---|",
    ]
    for key in ("C1", "C2", "C3", "C4"):
        r = p[key]
        s = r["score_stats"]
        lines.append(
            f"| {key} | {s['pos_mean']:.3f} / {s['pos_p10']:.3f} / "
            f"{s['pos_p50']:.3f} / {s['pos_p90']:.3f} | "
            f"{s['neg_mean']:.3f} / {s['neg_p50']:.3f} / "
            f"{s['neg_p90']:.3f} / {s['neg_max']:.3f} |")
    lines += [
        "",
        "## 成功 / 失败案例",
        "",
        "| 类别 | ID | 分数 P | clean 阈值决策 | GN20 阈值决策 | Pilot 见过 | 案例音频 |",
        "|---|---|---:|---|---|---|---|",
    ]
    if m["cases"]:
        for c in m["cases"]:
            lines.append(
                f"| {c['category']} | {c['id']} | {c['score_P']:.3f} | "
                f"{c['decision_clean']} | {c['decision_gn20']} | "
                f"{c['pilot_seen']} | {c.get('case_audio_path') or 'n/a'} |")
    else:
        lines.append("| 无 | - | - | - | - | - | - |")
    if "Parallel_A_P" in m.get("parallel", {}):
        pp = m["parallel"]["Parallel_A_P"]
        lines += [
            "",
            "## 次级对照：Parallel_A_P",
            "",
            "| 场景 | TP/正例 | TPR | FP/负例 | FPR |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, name in (("C1", "Clean fixed on Clean"),
                          ("C2", "Clean fixed on GN20"),
                          ("C3", "GN20 calibrated on GN20"),
                          ("C4", "GN20 calibrated on Clean")):
            r = pp[key]
            lines.append(
                f"| {name} | {r['tp']}/{r['n_pos']} | {r['tpr']:.3f} | "
                f"{r['fp']}/{r['n_neg']} | {r['fpr']:.3f} |")
        d = pp["delta_gn20_cal_vs_clean_fixed"]
        lines.append("")
        lines.append(
            f"Parallel 配对差 C3−C2：ΔTPR {d['d_tpr']:+.3f} "
            f"{fmt_ci(d['d_tpr_cluster95'])}，ΔFPR {d['d_fpr']:+.3f} "
            f"{fmt_ci(d['d_fpr_cluster95'])}。")
    c1, c2, c3, c4 = p["C1"], p["C2"], p["C3"], p["C4"]
    lines += [
        "",
        "## 结论（由冻结阈值与测试计数自动生成）",
        "",
        f"- Clean 固定阈值在 Clean 上：TPR {c1['tpr']:.3f} "
        f"({c1['tp']}/{c1['n_pos']})，FPR {c1['fpr']:.3f} "
        f"({c1['fp']}/{c1['n_neg']})。",
        f"- Clean 固定阈值迁到 GN20：TPR {c2['tpr']:.3f} "
        f"({c2['tp']}/{c2['n_pos']})，FPR {c2['fpr']:.3f} "
        f"({c2['fp']}/{c2['n_neg']})；相对 Clean 的 TPR 变化 "
        f"{c2['tpr'] - c1['tpr']:+.3f}。"
        + ("方向与 Pilot 的 TPR 损失一致。" if c2["tpr"] < c1["tpr"]
           else "未复现 Pilot 的 TPR 损失方向。"),
        f"- GN20 校准阈值在 GN20 上：TPR {c3['tpr']:.3f} "
        f"({c3['tp']}/{c3['n_pos']})，FPR {c3['fpr']:.3f} "
        f"({c3['fp']}/{c3['n_neg']})；相对 Clean 固定阈值的 ΔTPR "
        f"{pd['d_tpr']:+.3f}，ΔFPR {pd['d_fpr']:+.3f}。",
        f"- GN20 校准阈值反向用于 Clean：TPR {c4['tpr']:.3f}，FPR "
        f"{c4['fpr']:.3f} ({c4['fp']}/{c4['n_neg']})；"
        "用于判断该阈值是否可无条件跨条件复用。",
        "",
    ]
    if pd["d_tpr"] > 0 and pd["d_fpr"] > 0:
        lines.append(
            "读数：GN20 校准把 TPR 点估计提高，同时 FPR 点估计也上升；"
            "这是阈值操作点代价，不是无代价改进。")
    elif pd["d_tpr"] > 0:
        lines.append(
            "读数：GN20 校准把 TPR 点估计提高，且在 100 个测试负例中"
            "未观察到 FPR 上升；但 100 负例的 0 FP 区间上界约 0.0295，"
            "不能据此保证 1% FPR，也不能外推为普遍无代价。")
    else:
        lines.append(
            "读数：GN20 校准未提高 TPR 点估计；不应把阈值迁移当作有效改进。")
    if c4["fpr"] > c3["fpr"]:
        lines.append(
            "读数：把 GN20 阈值直接用于 Clean 会使 FPR 点估计上升，"
            "说明改进来自条件特定校准，而不是单纯降低阈值。")
    lines += [
        "",
        "## 解释边界",
        "",
        "- 这不是论文官方阈值或部署验证；P 是 PerTh decoder confidence。",
        "- 30 个校准负例的 0 FP 单侧 95% CP 上界为 0.0950，"
        "100 个测试负例的 0 FP 上界约 0.0295；**不声称 TPR@1%FPR**。",
        "- 完整测试集包含 Pilot 已观察的 10 正例/20 负例；它们未参与阈值拟合，"
        "但确认实验并非完全未观察这些样本。",
        "- GN20 仅一个 SNR-20 噪声实现；不外推到其他 SNR 或攻击组合。",
        "- 若 FPR 同时上升，必须报告为阈值操作点代价；不能宣称无代价改进。",
    ]
    (outdir / "analysis.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- CLI

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audit", "fit", "evaluate", "analyze"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--include-parallel", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        audit(args, outdir)
    elif args.stage == "fit":
        fit(args, outdir)
    elif args.stage == "evaluate":
        evaluate(args, outdir)
    elif args.stage == "analyze":
        analyze(args, outdir)


if __name__ == "__main__":
    main()