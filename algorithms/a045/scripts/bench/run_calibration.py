#!/usr/bin/env python3
"""Independent calibration prototype for A045 Any-survival thresholds.

Stages
------
collect : score calibration/test clips under selected conditions; resumable.
fit     : fit joint-OR thresholds on calibration speakers and evaluate the
          untouched test speakers; writes thresholds and metrics.

The default limits are deliberately tiny.  A full run requires an explicit
decision; see docs/bench/CALIBRATION_DESIGN.md.  This script never tunes on
the test set.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import run_smoke as S  # noqa: E402

MANIFEST = REPO / "data/bench/manifest.json"
DEFAULT_OUT = REPO / "evidence/bench/calibration_selftest"
METHODS = {
    "A": ("A",),
    "A_T": ("A_T",),
    "P": ("P",),
    "Parallel_A_P": ("A", "P"),
    "PA_TFM": ("A", "P"),
    "Parallel_AT_P": ("A_T", "P"),
    "MaskNet_AT_P": ("A_T", "P"),
}
PAYLOAD_CHANNEL = {
    "A": "A",
    "A_T": "A_T",
    "P": None,
    "Parallel_A_P": "A",
    "PA_TFM": "A",
    "Parallel_AT_P": "A_T",
    "MaskNet_AT_P": "A_T",
}
PAYLOAD_BIT_FIELD = {"A": "A_bit_acc", "A_T": "A_T_bit_acc"}
CONDITIONS = ["NA", "MP3", "OPUS", "GN20", "RS8", "LP3400"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def manifest_rows() -> dict:
    data = json.loads(MANIFEST.read_text())
    return {
        "cal": data["samples"]["calibration_negative"],
        "test_pos": data["samples"]["test"],
        "test_neg": data["samples"]["test_negative"],
    }


def spread_by_speaker(rows: list[dict], limit: int | None) -> list[dict]:
    """Take a deterministic round-robin sample across speakers.

    Manifest rows are grouped by speaker; head slicing would concentrate a
    small pilot on one or two speakers and invalidate speaker-level CIs.
    """
    if not limit or limit >= len(rows):
        return list(rows)
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        sid = row["speaker_id"]
        if sid not in groups:
            groups[sid] = []
            order.append(sid)
        groups[sid].append(row)
    out = []
    depth = 0
    while len(out) < limit:
        progressed = False
        for sid in order:
            if depth < len(groups[sid]):
                out.append(groups[sid][depth])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        depth += 1
    return out


def existing_keys(path: Path) -> set[str]:
    keys = set()
    if not path.exists():
        return keys
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                continue
    return keys


def record_key(split: str, role: str, uid: str, method: str | None, cond: str) -> str:
    return f"{split}|{role}|{uid}|{method or '-'}|{cond}"


def append_record(fh, doc: dict) -> None:
    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    fh.flush()


def collect(args: argparse.Namespace, outdir: Path) -> None:
    rows = manifest_rows()
    cal = spread_by_speaker(rows["cal"], args.cal_limit)
    test_pos = spread_by_speaker(rows["test_pos"], args.test_pos_limit)
    test_neg = spread_by_speaker(rows["test_neg"], args.test_neg_limit)
    methods = args.methods
    conditions = args.conditions
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"unknown method: {method}")

    records_path = outdir / "records.jsonl"
    meta_path = outdir / "collect_meta.json"
    meta = {
        "schema": "a045.calibration.collect.v1",
        "created_at": utc_now(),
        "config": {
            "cal_limit": args.cal_limit,
            "test_pos_limit": args.test_pos_limit,
            "test_neg_limit": args.test_neg_limit,
            "methods": methods,
            "conditions": conditions,
            "threads": args.threads,
            "selection": "speaker_round_robin",
        },
        "manifest_sha256": C.sha256_file(MANIFEST),
        "environment": S.environment(),
        "samples": {
            "cal": [r["id"] for r in cal],
            "test_pos": [r["id"] for r in test_pos],
            "test_neg": [r["id"] for r in test_neg],
        },
    }
    previous = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if previous and previous.get("config") != meta["config"]:
        raise SystemExit("collect config differs from existing run; use a new --out or delete it")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    done = existing_keys(records_path)
    print(f"[collect] existing records: {len(done)}", flush=True)
    models = C.load_models(threads=args.threads)
    started = time.time()
    total = len(cal) + len(test_pos) + len(test_neg)
    index = 0

    def handle_clip(row: dict, split: str, roles: list[str]) -> None:
        nonlocal index
        index += 1
        uid = row["id"]
        print(f"[{index}/{total}] {split} {uid} roles={roles}", flush=True)
        x = C.load_wave(Path(row["wav_path"]))
        residuals = C.make_residuals(models, x)
        built = C.build_variants(models, x, residuals)
        with records_path.open("a") as fh:
            for cond in conditions:
                clean_att, clean_meta = C.attack(built["clean"]["waveform"], cond)
                if "negative" in roles:
                    key = record_key(split, "negative", uid, None, cond)
                    if key not in done:
                        rec = {
                            "key": key, "split": split, "role": "negative",
                            "id": uid, "speaker_id": row["speaker_id"],
                            "gender": row["gender"], "condition": cond,
                            "method": None, "scores": C.score(models, clean_att),
                            "attack_meta": clean_meta,
                        }
                        append_record(fh, rec)
                        done.add(key)
                for method in methods:
                    if "positive" not in roles:
                        continue
                    key = record_key(split, "positive", uid, method, cond)
                    if key in done:
                        continue
                    wave = built[method]["waveform"]
                    att, meta_attack = C.attack(wave, cond)
                    rec = {
                        "key": key, "split": split, "role": "positive",
                        "id": uid, "speaker_id": row["speaker_id"],
                        "gender": row["gender"], "condition": cond,
                        "method": method, "scores": C.score(models, att),
                        "attack_meta": meta_attack,
                    }
                    append_record(fh, rec)
                    done.add(key)

    for row in cal:
        handle_clip(row, "cal", ["negative", "positive"])
    for row in test_pos:
        handle_clip(row, "test", ["positive"])
    for row in test_neg:
        handle_clip(row, "test", ["negative"])
    print(f"[collect] done in {time.time() - started:.1f}s; "
          f"{len(done)} records", flush=True)


def load_records(path: Path) -> list[dict]:
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def thresholds_from_values(values: np.ndarray, max_candidates: int) -> np.ndarray:
    values = np.unique(np.asarray(values, dtype=float))
    if values.size == 0:
        raise ValueError("no negative scores")
    if values.size > max_candidates:
        qs = np.linspace(0, 1, max_candidates)
        values = np.unique(np.quantile(values, qs))
    above = np.nextafter(values.max(), np.inf)
    return np.concatenate([values, [above]])


def cp_upper_one_sided(k: int, n: int, level: float = 0.95) -> float:
    from scipy.stats import beta
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(level, k + 1, n - k))


def decide(rec: dict, channels: tuple[str, ...], thresholds: tuple[float, ...]) -> bool:
    return any(rec["scores"][c] >= t for c, t in zip(channels, thresholds))


def fit_thresholds(neg: list[dict], pos: list[dict], channels: tuple[str, ...],
                   alpha: float, conservative: bool, max_candidates: int) -> dict:
    n_neg, n_pos = len(neg), len(pos)
    if n_neg == 0 or n_pos == 0:
        raise ValueError("need both negative and positive calibration records")
    if len(channels) == 1:
        ch = channels[0]
        neg_s = np.array([r["scores"][ch] for r in neg], dtype=float)
        pos_s = np.array([r["scores"][ch] for r in pos], dtype=float)
        cands = thresholds_from_values(neg_s, max_candidates)
        fpr = (neg_s[None, :] >= cands[:, None]).mean(axis=1)
        tpr = (pos_s[None, :] >= cands[:, None]).mean(axis=1)
        feasible = []
        for i, tau in enumerate(cands):
            fp = int((neg_s >= tau).sum())
            ok = (cp_upper_one_sided(fp, n_neg) <= alpha) if conservative else (fpr[i] <= alpha)
            if ok:
                feasible.append((i, tpr[i], fpr[i], fp, tau))
        if not feasible:
            return {"feasible": False, "channels": list(channels),
                    "n_neg": n_neg, "n_pos": n_pos}
        # max TPR, then min FPR, then largest threshold
        best = sorted(feasible, key=lambda z: (-z[1], z[2], -z[4]))[0]
        i, tpr_v, fpr_v, fp, tau = best
        return {
            "feasible": True, "channels": list(channels),
            "thresholds": [float(tau)],
            "cal_tpr": float(tpr_v), "cal_fpr": float(fpr_v),
            "cal_fp": fp, "cal_n_neg": n_neg, "cal_n_pos": n_pos,
            "conservative": conservative, "alpha": alpha,
            "candidate_count": int(cands.size),
        }

    ca, cb = channels
    neg_a = np.array([r["scores"][ca] for r in neg], dtype=float)
    neg_b = np.array([r["scores"][cb] for r in neg], dtype=float)
    pos_a = np.array([r["scores"][ca] for r in pos], dtype=float)
    pos_b = np.array([r["scores"][cb] for r in pos], dtype=float)
    ta = thresholds_from_values(neg_a, max_candidates)
    tb = thresholds_from_values(neg_b, max_candidates)
    hit_a = (neg_a[None, :] >= ta[:, None]).astype(np.float32)
    hit_b = (neg_b[None, :] >= tb[:, None]).astype(np.float32)
    fp_count = (hit_a.sum(1)[:, None] + hit_b.sum(1)[None, :]
                - hit_a @ hit_b.T).astype(np.int64)
    pos_hit_a = (pos_a[None, :] >= ta[:, None]).astype(np.float32)
    pos_hit_b = (pos_b[None, :] >= tb[:, None]).astype(np.float32)
    tpr_mat = (pos_hit_a.sum(1)[:, None] + pos_hit_b.sum(1)[None, :]
               - pos_hit_a @ pos_hit_b.T) / n_pos
    fpr_mat = fp_count / n_neg

    if conservative:
        # CP upper bound depends only on the integer FP count; precompute it.
        ok_by_k = np.array(
            [cp_upper_one_sided(k, n_neg) <= alpha for k in range(n_neg + 1)],
            dtype=bool)
        feasible_mask = ok_by_k[fp_count]
    else:
        feasible_mask = fpr_mat <= alpha
    if not feasible_mask.any():
        return {"feasible": False, "channels": list(channels),
                "n_neg": n_neg, "n_pos": n_pos}

    masked_tpr = np.where(feasible_mask, tpr_mat, -1.0)
    best_tpr = float(masked_tpr.max())
    cand = np.argwhere(np.isclose(masked_tpr, best_tpr, atol=1e-12))
    # Tie-break: minimum FPR, then maximum minimum positive margin.
    iqr_a = max(float(np.percentile(neg_a, 75) - np.percentile(neg_a, 25)), 1e-9)
    iqr_b = max(float(np.percentile(neg_b, 75) - np.percentile(neg_b, 25)), 1e-9)
    shortlist = sorted(
        ((int(i), int(j)) for i, j in cand),
        key=lambda ij: (fpr_mat[ij], -(ta[ij[0]] + tb[ij[1]])))[:200]
    best = None
    for i, j in shortlist:
        margin = float(np.min(np.minimum(
            (pos_a - ta[i]) / iqr_a, (pos_b - tb[j]) / iqr_b)))
        key = (-margin, fpr_mat[i, j], ta[i] + tb[j])
        if best is None or key < best[0]:
            best = (key, i, j, margin)
    _, i, j, margin = best
    return {
        "feasible": True, "channels": list(channels),
        "thresholds": [float(ta[i]), float(tb[j])],
        "cal_tpr": float(tpr_mat[i, j]), "cal_fpr": float(fpr_mat[i, j]),
        "cal_fp": int(fp_count[i, j]), "cal_n_neg": n_neg, "cal_n_pos": n_pos,
        "conservative": conservative, "alpha": alpha,
        "candidate_count": int(ta.size * tb.size),
        "min_positive_margin_iqr": margin,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def cp_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    from scipy.stats import beta
    if n <= 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def cluster_bootstrap(records: list[dict], predicate, n_boot: int, seed: int) -> list[float]:
    if not records:
        return [None, None]
    by_speaker = defaultdict(list)
    for r in records:
        by_speaker[r["speaker_id"]].append(r)
    speakers = list(by_speaker)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(speakers, size=len(speakers), replace=True)
        sample = [r for sid in draw for r in by_speaker[sid]]
        vals.append(float(np.mean([predicate(r) for r in sample])))
    if not vals:
        return [None, None]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def scenario_metrics(neg: list[dict], pos: list[dict], method: str,
                     thresholds: list[float], n_boot: int) -> dict:
    channels = METHODS[method]
    t = tuple(thresholds)
    neg_hit = [decide(r, channels, t) for r in neg]
    pos_hit = [decide(r, channels, t) for r in pos]
    fp, tp = int(sum(neg_hit)), int(sum(pos_hit))
    fpr, tpr = fp / len(neg), tp / len(pos)
    payload_channel = PAYLOAD_CHANNEL[method]
    payload_hits = []
    if payload_channel is not None:
        field = PAYLOAD_BIT_FIELD[payload_channel]
        for r, hit in zip(pos, pos_hit):
            payload_hits.append(bool(hit and r["scores"][field] == 1.0))
    components = Counter()
    for r, hit in zip(pos, pos_hit):
        flags = tuple(r["scores"][c] >= tt for c, tt in zip(channels, t))
        components["+".join(
            c for c, f in zip(channels, flags) if f) or "none"] += 1
    neg_components = Counter()
    for r, hit in zip(neg, neg_hit):
        flags = tuple(r["scores"][c] >= tt for c, tt in zip(channels, t))
        neg_components["+".join(
            c for c, f in zip(channels, flags) if f) or "none"] += 1
    return {
        "method": method, "channels": list(channels), "thresholds": list(thresholds),
        "n_neg": len(neg), "n_pos": len(pos),
        "fp": fp, "fpr": fpr, "fpr_wilson95": wilson_ci(fp, len(neg)),
        "fpr_cluster_bootstrap95": cluster_bootstrap(
            neg, lambda r: decide(r, channels, t), n_boot, 20261121),
        "tp": tp, "tpr": tpr, "tpr_wilson95": wilson_ci(tp, len(pos)),
        "tpr_cluster_bootstrap95": cluster_bootstrap(
            pos, lambda r: decide(r, channels, t), n_boot, 20261122),
        "payload_tpr": (float(np.mean(payload_hits)) if payload_hits else None),
        "payload_n": (len(payload_hits) if payload_hits else 0),
        "positive_components": dict(components),
        "negative_components": dict(neg_components),
        "score_stats": {
            c: {
                "pos_mean": float(np.mean([r["scores"][c] for r in pos])),
                "pos_p10": float(np.percentile([r["scores"][c] for r in pos], 10)),
                "pos_p90": float(np.percentile([r["scores"][c] for r in pos], 90)),
                "neg_mean": float(np.mean([r["scores"][c] for r in neg])),
                "neg_p90": float(np.percentile([r["scores"][c] for r in neg], 90)),
                "neg_max": float(np.max([r["scores"][c] for r in neg])),
            }
            for c in channels
        },
    }


def fit(args: argparse.Namespace, outdir: Path) -> None:
    records = load_records(outdir / "records.jsonl")
    methods = args.methods
    conditions = args.conditions
    n_boot = args.bootstrap
    meta_path = outdir / "collect_meta.json"
    collect_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    collect_config = collect_meta.get("config", {})
    # Fit-time CLI defaults are not evidence of how many clips were collected;
    # derive the actual split sizes from the records themselves.
    cal_ids = {r["id"] for r in records if r["split"] == "cal"}
    test_pos_ids = {r["id"] for r in records
                    if r["split"] == "test" and r["role"] == "positive"}
    test_neg_ids = {r["id"] for r in records
                    if r["split"] == "test" and r["role"] == "negative"}
    actual_limits = {
        "cal_limit": len(cal_ids),
        "test_pos_limit": len(test_pos_ids),
        "test_neg_limit": len(test_neg_ids),
    }
    collect_methods = collect_config.get("methods")
    collect_conditions = collect_config.get("conditions")
    if collect_methods and sorted(methods) != sorted(collect_methods):
        raise SystemExit(f"fit methods {methods} differ from collected {collect_methods}")
    if collect_conditions and sorted(conditions) != sorted(collect_conditions):
        raise SystemExit(
            f"fit conditions {conditions} differ from collected {collect_conditions}")
    # Group records.
    buckets = defaultdict(list)
    for r in records:
        if r["role"] == "negative":
            buckets[(r["split"], "negative", r["condition"])].append(r)
        else:
            buckets[(r["split"], "positive", r["method"], r["condition"])].append(r)

    def get(split, role, cond, method=None):
        key = (split, role, method, cond) if role == "positive" else (split, role, cond)
        return buckets.get(key, [])

    missing = []
    for cond in conditions:
        if not get("cal", "negative", cond):
            missing.append(("cal", "negative", cond, None))
        for m in methods:
            if not get("cal", "positive", cond, m):
                missing.append(("cal", "positive", cond, m))
            if not get("test", "positive", cond, m):
                missing.append(("test", "positive", cond, m))
        if not get("test", "negative", cond):
            missing.append(("test", "negative", cond, None))
    if missing:
        raise SystemExit(f"missing records: {missing[:12]}")

    result = {
        "schema": "a045.calibration.fit.v1",
        "generated_at": utc_now(),
        "config": {
            **vars(args),
            "methods": methods,
            "conditions": conditions,
            "alpha": args.alpha,
            **actual_limits,
            "threads": collect_config.get("threads", args.threads),
            "collect_config": collect_config,
            "collect_meta_sha256": (
                C.sha256_file(meta_path) if meta_path.exists() else None),
            "test_used_for_thresholds": False,
        },
        "records": len(records),
        "thresholds": {"empirical": {}, "conservative": {}, "oracle": {}},
        "test": {"fixed_clean": {}, "oracle": {}},
    }

    # Fit clean thresholds once, then use them for every condition.
    for method in methods:
        for label, cons in [("empirical", False), ("conservative", True)]:
            fit_clean = fit_thresholds(
                get("cal", "negative", "NA"), get("cal", "positive", "NA", method),
                METHODS[method], args.alpha, cons, args.max_candidates)
            result["thresholds"][label][method] = fit_clean
        # Oracle thresholds for every condition.
        for cond in conditions:
            result["thresholds"]["oracle"].setdefault(cond, {})[method] = fit_thresholds(
                get("cal", "negative", cond), get("cal", "positive", cond, method),
                METHODS[method], args.alpha, False, args.max_candidates)

    for cond in conditions:
        result["test"]["fixed_clean"].setdefault(cond, {})
        result["test"]["oracle"].setdefault(cond, {})
        for method in methods:
            th = result["thresholds"]["empirical"][method]
            if th.get("feasible"):
                result["test"]["fixed_clean"][cond][method] = scenario_metrics(
                    get("test", "negative", cond), get("test", "positive", cond, method),
                    method, th["thresholds"], n_boot)
            else:
                result["test"]["fixed_clean"][cond][method] = {"feasible": False}
            oracle = result["thresholds"]["oracle"][cond][method]
            if oracle.get("feasible"):
                result["test"]["oracle"][cond][method] = scenario_metrics(
                    get("test", "negative", cond), get("test", "positive", cond, method),
                    method, oracle["thresholds"], n_boot)
            else:
                result["test"]["oracle"][cond][method] = {"feasible": False}

    result["caveats"] = [
        "Self-test or explicit limited run; sample size may be too small for 1% FPR.",
        "Thresholds use calibration speakers only; test speakers are untouched.",
        "P is PerTh decoder confidence, not an independent detector.",
        "A_T payload is known broken; A_T is a presence-only diagnostic.",
        "PA-TFM and MaskNet labels follow METHOD_IDENTITY.md and are not paper-value reproductions.",
        "Cluster bootstrap resamples speakers, not clips.",
    ]
    (outdir / "thresholds.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2))
    write_analysis(outdir, result)
    print(f"[fit] wrote {outdir / 'thresholds.json'}", flush=True)


def write_analysis(outdir: Path, result: dict) -> None:
    lines = ["# Calibration prototype output", "",
             f"- generated: {result['generated_at']}",
             f"- records: {result['records']}",
             f"- alpha: {result['config']['alpha']}",
             f"- calibration clips: {result['config']['cal_limit']}",
             f"- test positives: {result['config']['test_pos_limit']}",
             f"- test negatives: {result['config']['test_neg_limit']}",
             f"- test used for thresholds: {result['config']['test_used_for_thresholds']}",
             "", "## Fixed clean thresholds", ""]
    lines.append("| method | threshold(s) | cal TPR | cal FPR |")
    lines.append("|---|---|---:|---:|")
    for method in result["config"]["methods"]:
        th = result["thresholds"]["empirical"][method]
        if not th.get("feasible"):
            lines.append(f"| {method} | infeasible | n/a | n/a |")
            continue
        tau = " / ".join(f"{t:.6f}" for t in th["thresholds"])
        lines.append(
            f"| {method} | {tau} | "
            f"{th['cal_tpr']:.3f} ({round(th['cal_tpr'] * th['cal_n_pos'])}/{th['cal_n_pos']}) | "
            f"{th['cal_fpr']:.3f} ({th['cal_fp']}/{th['cal_n_neg']}) |")
    lines.append("")

    lines.append("## Conservative one-sided CP thresholds")
    lines.append("")
    lines.append("| method | feasible |")
    lines.append("|---|---|")
    for method in result["config"]["methods"]:
        th = result["thresholds"]["conservative"][method]
        lines.append(f"| {method} | {th.get('feasible')} |")
    n_neg = next(
        (v["cal_n_neg"] for v in result["thresholds"]["empirical"].values()
         if v.get("feasible")), None)
    if n_neg:
        lines.append("")
        lines.append(
            f"One-sided 95% CP upper bound for 0/{n_neg} false positives is "
            f"{cp_upper_one_sided(0, n_neg):.4f}; it must be <= alpha for a "
            "conservative threshold to exist.")
    lines.append("")

    lines.append("## Test metrics under fixed clean thresholds")
    lines.append("")
    for cond in result["config"]["conditions"]:
        lines.append(f"### {cond}")
        lines.append("")
        lines.append("| method | FPR (Wilson 95%) | FPR (speaker cluster 95%) | "
                     "TPR (Wilson 95%) | TPR (speaker cluster 95%) | payload TPR |")
        lines.append("|---|---|---|---|---|---:|")
        for method in result["config"]["methods"]:
            m = result["test"]["fixed_clean"][cond].get(method, {})
            if "tpr" not in m:
                lines.append(f"| {method} | n/a | n/a | n/a | n/a | n/a |")
                continue
            fw = m["fpr_wilson95"]
            fc = m["fpr_cluster_bootstrap95"]
            tw = m["tpr_wilson95"]
            tc = m["tpr_cluster_bootstrap95"]
            pt = m.get("payload_tpr")
            lines.append(
                f"| {method} | {m['fpr']:.3f} ({m['fp']}/{m['n_neg']}) "
                f"[{fw[0]:.3f}, {fw[1]:.3f}] | "
                f"[{fc[0]:.3f}, {fc[1]:.3f}] | "
                f"{m['tpr']:.3f} ({m['tp']}/{m['n_pos']}) "
                f"[{tw[0]:.3f}, {tw[1]:.3f}] | "
                f"[{tc[0]:.3f}, {tc[1]:.3f}] | "
                f"{'n/a' if pt is None else f'{pt:.3f}'} |")
        lines.append("")
    lines.append("Pilot/limited run: no 1% FPR or paper-style TPR claim is warranted.")
    (outdir / "analysis.md").write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "fit"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--methods", nargs="+", default=["A", "A_T", "P", "Parallel_A_P", "PA_TFM"])
    ap.add_argument("--conditions", nargs="+", default=["NA"])
    ap.add_argument("--cal-limit", type=int, default=12)
    ap.add_argument("--test-pos-limit", type=int, default=6)
    ap.add_argument("--test-neg-limit", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--max-candidates", type=int, default=400)
    ap.add_argument("--bootstrap", type=int, default=2000)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        collect(args, outdir)
    else:
        fit(args, outdir)