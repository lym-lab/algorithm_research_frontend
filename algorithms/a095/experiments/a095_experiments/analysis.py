"""Final scientific checks and paired statistics for a completed formal run.

This module never re-runs inference. It audits the run artefacts, recomputes
paired statistics from metrics.json, analyses the clipping control study, and
writes reproducible tables, figures, and a Markdown summary under
``<run-dir>/analysis/``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from .methods import load_methods
from .report import ABLATION_LABELS, COLORS

CONF = 0.95
BOOTSTRAP = 2000
RNG_SEED = 1234

METRICS = [
    ("cam_similarity", "CAM++ 相似度", "lower"),
    ("ecapa_similarity", "ECAPA 相似度", "lower"),
    ("wer", "逐句 WER", "lower"),
    ("duration_ratio", "时长比", "none"),
    ("clipped_ratio_pct", "PCM16 削波率 %", "lower"),
    ("vocoder_preclamp_peak_max", "clamp 前峰值", "none"),
    ("output_lufs", "输出 LUFS", "none"),
    ("lufs_delta", "LUFS 输出-源", "none"),
    ("inference_seconds", "推理秒", "lower"),
    ("peak_rss_mb", "峰值 RSS MB", "lower"),
]
PAIR_METRICS = [
    ("cam_similarity", "CAM++ 相似度"),
    ("ecapa_similarity", "ECAPA 相似度"),
    ("wer", "逐句 WER"),
    ("duration_ratio", "时长比"),
    ("clipped_ratio_pct", "PCM16 削波率 %"),
    ("output_lufs", "输出 LUFS"),
]
ABLATION_CONTRASTS = [
    ("rt_only", "nort_cfg", "RT 主效应（投影项关闭，rt_only - nort_cfg）"),
    ("rt_smooth21_fixed", "nort_smooth21",
     "RT 主效应（投影项开启，rt_smooth21_fixed - nort_smooth21）"),
    ("nort_smooth21", "nort_cfg",
     "投影项主效应（No-RT，nort_smooth21 - nort_cfg）"),
    ("rt_smooth21_fixed", "rt_only",
     "投影项主效应（RT，rt_smooth21_fixed - rt_only）"),
    ("smooth21", "rt_smooth21_fixed", "调优系数效应（smooth21 - rt_smooth21_fixed）"),
]
ABLATION_INTERACTION = (
    "交互效应（RT×投影项）",
    [("rt_smooth21_fixed", 1), ("nort_smooth21", -1),
     ("rt_only", -1), ("nort_cfg", 1)],
)
CONTRAST_EN = {
    "RT 主效应（投影项关闭，rt_only - nort_cfg）": "RT effect (proj off)",
    "RT 主效应（投影项开启，rt_smooth21_fixed - nort_smooth21）": "RT effect (proj on)",
    "投影项主效应（No-RT，nort_smooth21 - nort_cfg）": "Projection effect @ No-RT",
    "投影项主效应（RT，rt_smooth21_fixed - rt_only）": "Projection effect @ RT",
    "调优系数效应（smooth21 - rt_smooth21_fixed）": "Tuned vs fixed coefficients",
    "交互效应（RT×投影项）": "Interaction (RT x projection)",
}
CLIP_METRICS = [
    ("clipped_ratio", "PCM16 削波率"),
    ("cam_similarity", "CAM++ 相似度"),
    ("ecapa_similarity", "ECAPA 相似度"),
    ("wer", "逐句 WER"),
    ("output_lufs", "输出 LUFS"),
    ("lufs_abs_error", "|输出-源 LUFS|"),
]


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def _clean(values) -> list[float]:
    out = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _mean_std(values) -> tuple[float | None, float | None]:
    values = _clean(values)
    if not values:
        return None, None
    if len(values) == 1:
        return round(values[0], 6), 0.0
    return round(float(np.mean(values)), 6), round(float(np.std(values, ddof=1)), 6)


def _t_interval(diffs) -> dict:
    values = _clean(diffs)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None,
                "t": None, "p": None, "dz": None, "positive": 0, "negative": 0, "zero": 0}
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    positive = sum(1 for value in values if value > 0)
    negative = sum(1 for value in values if value < 0)
    zero = n - positive - negative
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "std": 0.0, "ci_low": round(mean, 6),
                "ci_high": round(mean, 6), "t": None, "p": None, "dz": None,
                "positive": positive, "negative": negative, "zero": zero}
    se = sd / math.sqrt(n)
    if sd == 0:
        low = high = mean
        t_value = 0.0
        p_value = 1.0 if mean == 0 else 0.0
        dz = 0.0 if mean == 0 else math.copysign(float("inf"), mean)
    else:
        critical = float(stats.t.ppf(0.5 + CONF / 2, n - 1))
        low, high = mean - critical * se, mean + critical * se
        t_value = mean / se
        p_value = float(stats.ttest_1samp(values, 0.0).pvalue)
        dz = mean / sd
    return {
        "n": n, "mean": round(mean, 6), "std": round(sd, 6),
        "ci_low": round(low, 6), "ci_high": round(high, 6),
        "t": round(t_value, 4), "p": round(p_value, 6),
        "dz": round(dz, 4) if math.isfinite(dz) else None,
        "positive": positive, "negative": negative, "zero": zero,
    }


def _t_summary(values) -> dict:
    values = _clean(values)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if n > 1:
        critical = float(stats.t.ppf(0.5 + CONF / 2, n - 1))
        half = critical * sd / math.sqrt(n)
    else:
        half = 0.0
    return {"n": n, "mean": round(mean, 6), "std": round(sd, 6),
            "ci_low": round(mean - half, 6), "ci_high": round(mean + half, 6)}


def _paired(rows_a: list[dict], rows_b: list[dict], key: str) -> dict:
    a = {row["sample_id"]: row.get(key) for row in rows_a}
    b = {row["sample_id"]: row.get(key) for row in rows_b}
    diffs = []
    for sample_id in sorted(set(a) & set(b)):
        av, bv = a[sample_id], b[sample_id]
        if av is None or bv is None:
            continue
        try:
            diffs.append(float(av) - float(bv))
        except (TypeError, ValueError):
            continue
    result = _t_interval(diffs)
    result["_diffs"] = diffs
    return result


def _corr(xs, ys) -> tuple[float | None, float | None, int]:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if x is not None and y is not None
             and math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return None, None, len(pairs)
    x = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    if x.std() == 0 or y.std() == 0:
        return None, None, len(pairs)
    return (round(float(stats.pearsonr(x, y).statistic), 6),
            round(float(stats.spearmanr(x, y).statistic), 6), len(pairs))


def _corpus_stats(rows: list[dict]) -> dict:
    errors = 0
    words = 0
    for row in rows:
        if row.get("ref_words") is None:
            continue
        words += int(row["ref_words"])
        errors += sum(int(row.get(key) or 0)
                      for key in ("substitutions", "deletions", "insertions"))
    return {"corpus_wer": round(errors / words, 6) if words else None,
            "errors": errors, "words": words, "n": len(rows)}


def _bootstrap_corpus(rows: list[dict], n_boot: int = BOOTSTRAP,
                      seed: int = RNG_SEED) -> tuple[float | None, float | None]:
    usable = [row for row in rows if row.get("ref_words")]
    if len(usable) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    errors = np.array([sum(int(row.get(key) or 0)
                           for key in ("substitutions", "deletions", "insertions"))
                       for row in usable], dtype=float)
    words = np.array([int(row["ref_words"]) for row in usable], dtype=float)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(usable), len(usable))
        total_words = words[index].sum()
        values.append(errors[index].sum() / total_words if total_words else np.nan)
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return None, None
    return (round(float(np.percentile(values, 2.5)), 6),
            round(float(np.percentile(values, 97.5)), 6))


def _bootstrap_corpus_diff(rows_a: list[dict], rows_b: list[dict],
                           terms: list[tuple[str, int]] | None = None,
                           rows_map: dict[str, list[dict]] | None = None,
                           n_boot: int = BOOTSTRAP,
                           seed: int = RNG_SEED) -> tuple[float | None, float | None]:
    """Bootstrap CI for a paired corpus-WER contrast.

    Either compare rows_a - rows_b, or pass ``terms``/``rows_map`` for a
    linear combination such as an interaction contrast.
    """
    if terms is None:
        a = {row["sample_id"]: row for row in rows_a}
        b = {row["sample_id"]: row for row in rows_b}
        ids = sorted(set(a) & set(b))
        if len(ids) < 2:
            return None, None
        ids_for_boot = ids
    else:
        def _by_sample(value):
            if isinstance(value, dict):
                return value
            return {row["sample_id"]: row for row in value}

        maps = {method: _by_sample(rows_map[method]) for method, _ in terms}
        ids = sorted(set.intersection(*(set(maps[method]) for method, _ in terms)))
        if len(ids) < 2:
            return None, None
        ids_for_boot = ids

    def value_for(ids_subset):
        if terms is None:
            a_map = {row["sample_id"]: row for row in rows_a}
            b_map = {row["sample_id"]: row for row in rows_b}
            stats_a = _corpus_stats([a_map[sid] for sid in ids_subset])
            stats_b = _corpus_stats([b_map[sid] for sid in ids_subset])
            if stats_a["corpus_wer"] is None or stats_b["corpus_wer"] is None:
                return np.nan
            return stats_a["corpus_wer"] - stats_b["corpus_wer"]
        total = 0.0
        for method, sign in terms:
            subset = [maps[method][sid] for sid in ids_subset]
            value = _corpus_stats(subset)["corpus_wer"]
            if value is None:
                return np.nan
            total += sign * value
        return total

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(ids_for_boot), len(ids_for_boot))
        subset = [ids_for_boot[i] for i in index]
        value = value_for(subset)
        if math.isfinite(value):
            values.append(value)
    if not values:
        return None, None
    return (round(float(np.percentile(values, 2.5)), 6),
            round(float(np.percentile(values, 97.5)), 6))


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _fmt_ci(entry: dict, digits: int = 3) -> str:
    if entry.get("mean") is None:
        return "n/a"
    return (f"{entry['mean']:.{digits}f} "
            f"[{entry['ci_low']:.{digits}f}, {entry['ci_high']:.{digits}f}]")


def _fmt_msd_ci(entry: dict, digits: int = 3) -> str:
    if entry.get("mean") is None:
        return "n/a"
    sd = entry.get("std")
    sd_text = "n/a" if sd is None else f"{sd:.{digits}f}"
    return (f"{entry['mean']:.{digits}f} ± {sd_text} "
            f"[{entry['ci_low']:.{digits}f}, {entry['ci_high']:.{digits}f}]")


def _fmt_p(value) -> str:
    if value is None:
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _method_order(run_meta: dict, rows: list[dict]) -> list[str]:
    order = [method for method in run_meta.get("methods", []) if method in {r["method_id"] for r in rows}]
    for method in dict.fromkeys(row["method_id"] for row in rows):
        if method not in order:
            order.append(method)
    return order


def _method_label(rows: list[dict], method_id: str) -> str:
    for row in rows:
        if row["method_id"] == method_id:
            return row.get("method_label", method_id)
    return method_id


def _method_rows(rows: list[dict], method_id: str) -> list[dict]:
    return [row for row in rows if row["method_id"] == method_id
            and row.get("metric_status") == "ok"]


def _with_derived(rows: list[dict]) -> list[dict]:
    derived = []
    for row in rows:
        item = dict(row)
        if row.get("clipped_ratio") is not None:
            item["clipped_ratio_pct"] = round(float(row["clipped_ratio"]) * 100, 6)
        if row.get("output_lufs") is not None and row.get("source_lufs") is not None:
            item["lufs_delta"] = round(float(row["output_lufs"]) - float(row["source_lufs"]), 6)
        derived.append(item)
    return derived


# ---------------------------------------------------------------------------
# Completeness audit
# ---------------------------------------------------------------------------

def _check(name: str, passed: bool, detail: str, **extra) -> dict:
    entry = {"name": name, "passed": bool(passed), "detail": detail}
    entry.update(extra)
    return entry


def audit_completeness(run_dir: Path, run_meta: dict, metric_rows: list[dict],
                       run_records: list[dict], methods_cfg: list | None,
                       clip_dir: Path | None = None) -> dict:
    import soundfile as sf

    methods = list(run_meta.get("methods", []))
    samples = list(run_meta.get("samples", []))
    method_ids = {method.id for method in methods_cfg} if methods_cfg else set(methods)
    copy_methods = {method.id for method in methods_cfg if method.kind == "copy"} if methods_cfg else {"original"}
    copy_methods &= set(methods)
    infer_methods = [method for method in methods if method not in copy_methods]
    expected = {(method, sample) for method in methods for sample in samples}
    expected_infer = {(method, sample) for method in infer_methods for sample in samples}
    expected_orig = expected - expected_infer

    metrics_ok = [row for row in metric_rows if row.get("metric_status") == "ok"]
    metric_pairs = Counter((row["method_id"], row["sample_id"]) for row in metrics_ok)
    ok_run_pairs = Counter((row["method_id"], row["sample_id"]) for row in run_records
                           if row.get("status") == "ok")
    error_records = [row for row in run_records if row.get("status") != "ok"]
    ok_pairs = set(metric_pairs)
    missing = sorted(expected - ok_pairs)
    unexpected = sorted(ok_pairs - expected)
    duplicate_metrics = sorted(pair for pair, count in metric_pairs.items() if count > 1)
    duplicate_ok_runs = sorted(pair for pair, count in ok_run_pairs.items() if count > 1)
    unresolved = [row for row in error_records
                  if (row["method_id"], row["sample_id"]) not in ok_pairs]
    superseded = [row for row in error_records
                  if (row["method_id"], row["sample_id"]) in ok_pairs]
    metric_errors = [row for row in metric_rows if row.get("metric_status") != "ok"]

    checks: list[dict] = []
    total_expected = len(expected)
    checks.append(_check(
        "grid_complete",
        not missing and not unexpected,
        f"期望 {total_expected} 对（{len(methods)} 方法 × {len(samples)} 样本），"
        f"指标成功 {len(ok_pairs)} 对；缺失 {len(missing)}，多余 {len(unexpected)}。",
        expected=total_expected, present=len(ok_pairs), missing=len(missing),
        unexpected=len(unexpected),
    ))
    checks.append(_check(
        "inference_count",
        len(ok_pairs & expected_infer) == len(expected_infer),
        f"推理方法 {len(infer_methods)} 个 × {len(samples)} 样本 = "
        f"{len(expected_infer)} 次；成功 {len(ok_pairs & expected_infer)} 次。",
        expected=len(expected_infer), present=len(ok_pairs & expected_infer),
    ))
    checks.append(_check(
        "original_count",
        len(ok_pairs & expected_orig) == len(expected_orig),
        f"Original 对照期望 {len(expected_orig)} 条；成功 {len(ok_pairs & expected_orig)} 条。",
        expected=len(expected_orig), present=len(ok_pairs & expected_orig),
    ))
    checks.append(_check(
        "no_duplicate_metrics",
        not duplicate_metrics,
        f"metrics.json 中重复 (method, sample) 记录：{len(duplicate_metrics)} 对。",
        duplicates=duplicate_metrics[:20],
    ))
    checks.append(_check(
        "no_duplicate_success",
        not duplicate_ok_runs,
        f"runs.jsonl 中同一 (method, sample) 成功记录重复：{len(duplicate_ok_runs)} 对。",
        duplicates=duplicate_ok_runs[:20],
    ))
    checks.append(_check(
        "run_errors_resolved",
        not unresolved,
        f"runs.jsonl 错误记录 {len(error_records)} 条：已由后续成功记录覆盖 "
        f"{len(superseded)} 条，未解决 {len(unresolved)} 条。",
        unresolved=[{"method": row["method_id"], "sample": row["sample_id"],
                     "status": row.get("status"), "error": row.get("error")}
                    for row in unresolved[:20]],
    ))
    checks.append(_check(
        "metrics_errors",
        not metric_errors,
        f"指标计算失败 {len(metric_errors)} 条。",
        errors=[{"method": row["method_id"], "sample": row["sample_id"],
                 "error": row.get("metric_error")} for row in metric_errors[:20]],
    ))

    missing_outputs = []
    missing_raw = []
    missing_sidecars = []
    missing_meta = []
    for row in metrics_ok:
        output = Path(row["output_path"]) if row.get("output_path") else None
        if output is None or not output.exists() or output.stat().st_size == 0:
            missing_outputs.append(f"{row['method_id']}/{row['sample_id']}")
            continue
        if row["method_id"] in infer_methods:
            raw = Path(row["raw_path"]) if row.get("raw_path") else None
            if raw is None or not raw.exists() or raw.stat().st_size == 0:
                missing_raw.append(f"{row['method_id']}/{row['sample_id']}")
            meta = run_dir / "meta" / f"{row['method_id']}__{row['sample_id']}.json"
            if not meta.exists():
                missing_meta.append(str(meta))
            for kind in ("logs", "resources"):
                suffix = ".log" if kind == "logs" else ".csv"
                sidecar = run_dir / kind / f"{row['method_id']}__{row['sample_id']}{suffix}"
                if not sidecar.exists():
                    missing_sidecars.append(str(sidecar))
    checks.append(_check(
        "output_files",
        not missing_outputs,
        f"缺失/空输出音频 {len(missing_outputs)} 条。",
        missing=missing_outputs[:20],
    ))
    checks.append(_check(
        "raw_and_sidecars",
        not missing_raw and not missing_meta and not missing_sidecars,
        f"推理方法缺失 raw npy {len(missing_raw)} 条、meta {len(missing_meta)} 条、"
        f"log/resource {len(missing_sidecars)} 条。",
        missing_raw=missing_raw[:20], missing_meta=missing_meta[:20],
        missing_sidecars=missing_sidecars[:20],
    ))

    manifest = {}
    manifest_path = Path(run_meta.get("manifest", ""))
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            manifest = {}
    manifest_sha = {sample["id"]: sample.get("sha256") for sample in manifest.get("samples", [])}
    original_rows = [row for row in metrics_ok if row["method_id"] in copy_methods]
    original_mismatch = []
    original_legacy = []
    for row in original_rows:
        try:
            output_sha = _sha256(Path(row["output_path"]))
            source_sha = _sha256(Path(row["source_path"]))
        except OSError as exc:
            original_mismatch.append(f"{row['sample_id']}: {exc}")
            continue
        if output_sha != source_sha or (manifest_sha.get(row["sample_id"]) not in (None, source_sha)):
            original_mismatch.append(row["sample_id"])
        if row.get("inference_seconds") not in (0, 0.0, None) or row.get("peak_rss_mb") not in (0, 0.0, None):
            original_legacy.append(row["sample_id"])
    checks.append(_check(
        "original_byte_copy",
        not original_mismatch,
        f"Original 输出与源文件 sha256 不一致 {len(original_mismatch)} 条。",
        mismatches=original_mismatch[:20],
    ))
    checks.append(_check(
        "original_zero_cost",
        not original_legacy,
        f"Original 的推理耗时/RSS 未记为 0 的记录 {len(original_legacy)} 条。",
        samples=original_legacy[:20],
    ))

    infer_rows = [row for row in metrics_ok if row["method_id"] in infer_methods]
    byte_copy_infer = []
    source_sha_cache = {}
    for row in infer_rows:
        source = row.get("source_path")
        if not source:
            continue
        try:
            if source not in source_sha_cache:
                source_sha_cache[source] = _sha256(Path(source))
            if _sha256(Path(row["output_path"])) == source_sha_cache[source]:
                byte_copy_infer.append(f"{row['method_id']}/{row['sample_id']}")
        except OSError:
            continue
    checks.append(_check(
        "inference_not_copy",
        not byte_copy_infer,
        f"推理输出与源文件逐字节相同的记录 {len(byte_copy_infer)} 条（应为 0）。",
        samples=byte_copy_infer[:20],
    ))

    sr_rows = []
    sr_mismatch = []
    duration_mismatch = []
    for row in metrics_ok:
        if not row.get("output_path"):
            continue
        try:
            info = sf.info(row["output_path"])
        except (OSError, RuntimeError) as exc:
            sr_mismatch.append(f"{row['method_id']}/{row['sample_id']}: {exc}")
            continue
        expected_sr = 16000 if row["method_id"] in copy_methods else int(
            row.get("output_sample_rate") or 22050)
        sr_rows.append((row["method_id"], row["sample_id"], int(info.samplerate)))
        if row.get("output_sample_rate") not in (None, int(info.samplerate)):
            sr_mismatch.append(
                f"{row['method_id']}/{row['sample_id']}: metrics={row.get('output_sample_rate')} "
                f"header={info.samplerate}")
        if row["method_id"] in infer_methods and int(info.samplerate) != 22050:
            sr_mismatch.append(
                f"{row['method_id']}/{row['sample_id']}: official output sr={info.samplerate} != 22050")
        actual_duration = info.frames / info.samplerate if info.samplerate else 0.0
        if row.get("output_duration_sec") is not None and abs(
                actual_duration - float(row["output_duration_sec"])) > 0.02:
            duration_mismatch.append(
                f"{row['method_id']}/{row['sample_id']}: metrics={row['output_duration_sec']} "
                f"header={actual_duration:.3f}")
    checks.append(_check(
        "sample_rate_matches_metrics",
        not sr_mismatch,
        f"解码采样率与指标记录不一致 {len(sr_mismatch)} 条；推理输出应全部为 22050 Hz。",
        mismatches=sr_mismatch[:20],
    ))
    checks.append(_check(
        "duration_matches_metrics",
        not duration_mismatch,
        f"解码时长与指标记录偏差 >0.02 s 的记录 {len(duration_mismatch)} 条。",
        mismatches=duration_mismatch[:20],
    ))
    checks.append(_check(
        "no_24k_outputs",
        not any(sr == 24000 for _, _, sr in sr_rows),
        f"采样率 24000 Hz 的输出文件数：{sum(1 for _, _, sr in sr_rows if sr == 24000)}。",
    ))

    cfg_issues = []
    expected_global = {"seed": int(run_meta["seed"]), "steps": int(run_meta["steps"]),
                       "device": run_meta.get("device_effective")}
    for row in metrics_ok:
        for key, expected_value in expected_global.items():
            if row.get(key) is not None and str(row[key]) != str(expected_value):
                cfg_issues.append(f"{row['method_id']}/{row['sample_id']} {key}="
                                  f"{row[key]} != {expected_value}")
    method_expected = {}
    if methods_cfg:
        method_expected = {
            method.id: {
                "target": method.target, "ar_target": method.ar_target,
                "projection_mode": method.projection_mode,
                "smooth_kernel": method.smooth_kernel,
                "cfg1": method.scale1, "cfg2": method.scale2,
                "convert_style": method.convert_style,
                "anonymization_only": method.anonymization_only,
                "stage2_zero_condition": method.stage2_zero_condition,
                "vocoder_clamp": method.vocoder_clamp,
            } for method in methods_cfg if method.id in methods
        }
    for method, expected_cfg in method_expected.items():
        rows = [row for row in metrics_ok if row["method_id"] == method]
        for key, expected_value in expected_cfg.items():
            values = {str(row.get(key)) for row in rows}
            if values and values != {str(expected_value)}:
                cfg_issues.append(f"{method} {key}: observed={sorted(values)} "
                                  f"expected={expected_value}")
    checks.append(_check(
        "config_consistent",
        not cfg_issues,
        f"运行参数/方法配置与 run.json、methods_formal.json 不一致 {len(cfg_issues)} 项。",
        issues=cfg_issues[:30],
    ))

    random_targets = run_meta.get("random_targets", {})
    target_issues = []
    if method_expected:
        for row in metrics_ok:
            if row["method_id"] in copy_methods:
                continue
            expected_cfg = method_expected.get(row["method_id"], {})
            ar_target = expected_cfg.get("ar_target")
            selected = row.get("ar_target_selected")
            if ar_target == "random_pool":
                wanted = (random_targets.get(row["sample_id"]) or {}).get("path")
                if wanted is None or selected != wanted:
                    target_issues.append(
                        f"{row['method_id']}/{row['sample_id']}: selected={selected} wanted={wanted}")
            elif selected is not None:
                target_issues.append(
                    f"{row['method_id']}/{row['sample_id']}: unexpected external AR target {selected}")
    checks.append(_check(
        "random_target_consistent",
        not target_issues,
        f"随机目标池选择与 run.json 不一致 {len(target_issues)} 条。",
        issues=target_issues[:20],
    ))

    ar_issues = []
    zero_issues = []
    if method_expected:
        for row in metrics_ok:
            if row["method_id"] in copy_methods:
                continue
            expected_cfg = method_expected.get(row["method_id"], {})
            if expected_cfg.get("ar_target") == "random_pool":
                if not row.get("ar_target_used"):
                    ar_issues.append(f"{row['method_id']}/{row['sample_id']}: external AR not used")
                if int(row.get("ar_generate_calls") or 0) < 1:
                    ar_issues.append(f"{row['method_id']}/{row['sample_id']}: AR not called")
            elif row.get("ar_target_used"):
                ar_issues.append(f"{row['method_id']}/{row['sample_id']}: external AR used unexpectedly")
            expected_zero = bool(expected_cfg.get("anonymization_only")) and (
                expected_cfg.get("stage2_zero_condition") is not False)
            if bool(row.get("cfm_zero_condition_effective")) != expected_zero:
                zero_issues.append(
                    f"{row['method_id']}/{row['sample_id']}: zero={row.get('cfm_zero_condition_effective')} "
                    f"expected={expected_zero}")
    checks.append(_check(
        "stage1_ar_behavior",
        not ar_issues,
        f"AR 外部目标使用行为异常 {len(ar_issues)} 条。",
        issues=ar_issues[:20],
    ))
    checks.append(_check(
        "stage2_zero_behavior",
        not zero_issues,
        f"CFM 零条件行为异常 {len(zero_issues)} 条。",
        issues=zero_issues[:20],
    ))

    metrics_path = run_dir / "metrics.json"
    stale_outputs = []
    if metrics_path.exists():
        metrics_mtime = metrics_path.stat().st_mtime
        for row in metrics_ok:
            for key in ("output_path", "raw_path"):
                path = row.get(key)
                if path and Path(path).exists() and Path(path).stat().st_mtime > metrics_mtime + 1:
                    stale_outputs.append(f"{row['method_id']}/{row['sample_id']}:{key}")
    checks.append(_check(
        "metrics_fresh",
        not stale_outputs,
        f"在 metrics.json 之后被修改的输出/raw 文件 {len(stale_outputs)} 个。",
        stale=stale_outputs[:20],
    ))

    clip = audit_clip_study(clip_dir) if clip_dir else {"status": "not_run"}
    critical_names = {check["name"] for check in checks}
    failed = [check for check in checks if not check["passed"]]
    clip_failed = clip.get("status") == "fail"
    return {
        "run_id": run_meta.get("run_id"),
        "created_at": run_meta.get("created_at"),
        "expected": {"methods": len(methods), "samples": len(samples),
                     "pairs": total_expected, "inference": len(expected_infer),
                     "original": len(expected_orig)},
        "observed": {"metrics_ok": len(metrics_ok), "pairs_ok": len(ok_pairs),
                     "inference_ok": len(ok_pairs & expected_infer),
                     "original_ok": len(ok_pairs & expected_orig),
                     "run_records": len(run_records),
                     "run_errors": len(error_records),
                     "run_errors_superseded": len(superseded),
                     "metric_errors": len(metric_errors)},
        "checks": checks,
        "failed_checks": [check["name"] for check in failed],
        "critical_checks": sorted(critical_names),
        "clip_study": clip,
        "overall": "pass" if (not failed and not clip_failed) else "fail",
    }


def audit_clip_study(study_dir: Path) -> dict:
    import soundfile as sf

    study_dir = Path(study_dir)
    csv_path = study_dir / "clip_study.csv"
    if not csv_path.exists():
        return {"status": "not_run", "dir": str(study_dir)}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {"status": "fail", "dir": str(study_dir), "issues": ["clip_study.csv is empty"]}

    def as_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    methods = sorted({row["method_id"] for row in rows})
    samples = sorted({row["sample_id"] for row in rows})
    controls = [control for control in dict.fromkeys(row["control"] for row in rows)]
    expected = len(methods) * len(samples) * len(controls)
    keys = Counter((row["method_id"], row["sample_id"], row["control"]) for row in rows)
    duplicates = [key for key, count in keys.items() if count > 1]
    missing = expected - len(keys)
    issues = []
    if duplicates:
        issues.append(f"duplicate study rows: {len(duplicates)}")
    if missing:
        issues.append(f"missing study rows: {missing}")

    metric_errors = [f"{row['method_id']}/{row['sample_id']}/{row['control']}"
                     for row in rows if row.get("metric_status") != "ok"]
    if metric_errors:
        issues.append(f"metric errors: {len(metric_errors)}")

    manifest_path = study_dir / "clip_study.json"
    study = {}
    if manifest_path.exists():
        study = json.loads(manifest_path.read_text())
    official_sr = {}
    source_run = Path((study.get("meta") or {}).get("source_run", ""))
    official_metrics_path = source_run / "metrics.json"
    if official_metrics_path.exists():
        for row in json.loads(official_metrics_path.read_text()):
            if row.get("metric_status") == "ok":
                official_sr[(row["method_id"], row["sample_id"])] = row.get("output_sample_rate")

    sr_mismatch = []
    duration_mismatch = []
    variant_missing = []
    for row in rows:
        expected_sr = official_sr.get((row["method_id"], row["sample_id"]))
        study_sr = as_float(row.get("sample_rate"))
        if expected_sr is not None and study_sr is not None and int(expected_sr) != int(study_sr):
            sr_mismatch.append(
                f"{row['method_id']}/{row['sample_id']}: study={study_sr} official={expected_sr}")
        if int(study_sr or 0) == 24000:
            sr_mismatch.append(f"{row['method_id']}/{row['sample_id']}: 24000 Hz not regenerated")
        for key in ("wav_path", "float_path"):
            path = row.get(key)
            if not path or not Path(path).exists():
                variant_missing.append(f"{row['method_id']}/{row['sample_id']}/{row['control']}:{key}")
                continue
            try:
                info = sf.info(path)
            except (OSError, RuntimeError) as exc:
                variant_missing.append(f"{path}: {exc}")
                continue
            if study_sr is not None and int(info.samplerate) != int(study_sr):
                sr_mismatch.append(f"{path}: header={info.samplerate} row={study_sr}")
            if key == "wav_path" and row.get("output_duration_sec"):
                actual = info.frames / info.samplerate if info.samplerate else 0.0
                if abs(actual - float(row["output_duration_sec"])) > 0.02:
                    duration_mismatch.append(
                        f"{row['method_id']}/{row['sample_id']}/{row['control']}: "
                        f"metrics={row['output_duration_sec']} header={actual:.3f}")
    if sr_mismatch:
        issues.append(f"sample-rate mismatches: {len(sr_mismatch)}")
    if duration_mismatch:
        issues.append(f"duration mismatches: {len(duration_mismatch)}")
    if variant_missing:
        issues.append(f"missing variant files: {len(variant_missing)}")

    # The clamp_full variant should reproduce the official clamped output's
    # metrics closely; large divergence would invalidate the control path.
    clamp_diffs = defaultdict(list)
    for row in rows:
        if row["control"] != "clamp_full":
            continue
        for key in ("cam_similarity", "ecapa_similarity", "wer"):
            a, b = as_float(row.get(key)), as_float(row.get(f"official_{key}"))
            if a is not None and b is not None:
                clamp_diffs[key].append(abs(a - b))
    clamp_max = {key: round(max(values), 6) for key, values in clamp_diffs.items() if values}
    if any(value > 0.05 for value in clamp_max.values()):
        issues.append(f"clamp_full deviates from official: {clamp_max}")

    manifest_path = study_dir / "clip_study.json"
    hash_match = None
    stale_variants = []
    if study:
        official_hash = (study.get("meta") or {}).get("official_metrics_sha256")
        run_dir = Path((study.get("meta") or {}).get("source_run", ""))
        metrics_path = run_dir / "metrics.json"
        if official_hash and metrics_path.exists():
            hash_match = official_hash == _sha256(metrics_path)
            if not hash_match:
                issues.append("clip_study.json official_metrics_sha256 does not match metrics.json")
        study_mtime = manifest_path.stat().st_mtime
        for row in rows:
            for key in ("wav_path", "float_path"):
                path = row.get(key)
                if path and Path(path).exists() and Path(path).stat().st_mtime > study_mtime + 1:
                    stale_variants.append(path)
    if stale_variants:
        issues.append(f"variant files newer than clip_study.json: {len(stale_variants)}")

    return {
        "status": "pass" if not issues else "fail",
        "dir": str(study_dir),
        "methods": methods,
        "samples": samples,
        "controls": controls,
        "rows": len(rows),
        "expected_rows": expected,
        "metric_errors": metric_errors[:20],
        "duplicates": [list(key) for key in duplicates[:20]],
        "sr_mismatch": sr_mismatch[:20],
        "duration_mismatch": duration_mismatch[:20],
        "variant_missing": variant_missing[:20],
        "clamp_full_max_abs_diff": clamp_max,
        "official_metrics_hash_match": hash_match,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def build_statistics(run_meta: dict, rows: list[dict], methods_cfg: list | None) -> dict:
    rows = _with_derived(rows)
    order = _method_order(run_meta, rows)
    method_stats = []
    stats_by_method: dict[str, dict] = {}
    for method_id in order:
        subset = _method_rows(rows, method_id)
        if not subset:
            continue
        label = _method_label(rows, method_id)
        corpus = _corpus_stats(subset)
        corpus_low, corpus_high = _bootstrap_corpus(subset)
        entry = {
            "method_id": method_id, "method_label": label, "n": len(subset),
            "corpus_wer": corpus["corpus_wer"], "corpus_errors": corpus["errors"],
            "corpus_words": corpus["words"], "corpus_ci_low": corpus_low,
            "corpus_ci_high": corpus_high,
        }
        for key, _, _ in METRICS:
            summary = _t_summary(row.get(key) for row in subset)
            entry[key] = summary
        method_stats.append(entry)
        stats_by_method[method_id] = entry

    references = {"original": None, "seedvc": None}
    paired = {}
    for reference in ("original", "seedvc"):
        ref_rows = _method_rows(rows, reference)
        if not ref_rows:
            continue
        entries = []
        for method_id in order:
            if method_id == reference:
                continue
            subset = _method_rows(rows, method_id)
            if not subset:
                continue
            entry = {"method_id": method_id, "method_label": _method_label(rows, method_id),
                     "reference": reference, "n": len(subset)}
            for key, _ in PAIR_METRICS:
                result = _paired(subset, ref_rows, key)
                result.pop("_diffs", None)
                for stat_key, value in result.items():
                    entry[f"{key}_{stat_key}"] = value
            corpus_a = _corpus_stats(subset)
            corpus_b = _corpus_stats(ref_rows)
            diff = (corpus_a["corpus_wer"] - corpus_b["corpus_wer"]
                    if corpus_a["corpus_wer"] is not None and corpus_b["corpus_wer"] is not None
                    else None)
            low, high = _bootstrap_corpus_diff(subset, ref_rows)
            entry["corpus_wer_diff"] = round(diff, 6) if diff is not None else None
            entry["corpus_wer_ci_low"] = low
            entry["corpus_wer_ci_high"] = high
            entries.append(entry)
        paired[reference] = entries

    copy_ids = ({method.id for method in methods_cfg if method.kind == "copy"}
                if methods_cfg else {"original"})
    agreement_rows = [row for row in rows if row["method_id"] not in copy_ids]
    agreement_order = [method for method in order if method not in copy_ids]
    agreement = build_agreement(agreement_rows, agreement_order, paired.get("seedvc", []))
    ablation = build_ablation(rows, order, methods_cfg)
    return {
        "method_stats": method_stats,
        "stats_by_method": stats_by_method,
        "paired": paired,
        "agreement": agreement,
        "ablation": ablation,
        "sample_order": list(run_meta.get("samples", [])),
    }


def build_sample_pairs(rows: list[dict], reference: str) -> list[dict]:
    rows = _with_derived(rows)
    ref = {row["sample_id"]: row for row in _method_rows(rows, reference)}
    entries = []
    for row in rows:
        if row["method_id"] == reference:
            continue
        base = ref.get(row["sample_id"])
        if base is None:
            continue
        for key, label in PAIR_METRICS:
            value = row.get(key)
            base_value = base.get(key)
            delta = None
            if value is not None and base_value is not None:
                delta = round(float(value) - float(base_value), 6)
            entries.append({
                "method_id": row["method_id"],
                "method_label": row.get("method_label", row["method_id"]),
                "sample_id": row["sample_id"],
                "reference": reference,
                "metric": key,
                "metric_label": label,
                "value": value,
                "reference_value": base_value,
                "delta": delta,
            })
    return entries


def build_agreement(rows: list[dict], order: list[str], paired_seedvc: list[dict]) -> dict:
    metric_pairs = [(row.get("cam_similarity"), row.get("ecapa_similarity"))
                    for row in rows if row.get("metric_status") == "ok"]
    xs = [pair[0] for pair in metric_pairs]
    ys = [pair[1] for pair in metric_pairs]
    pearson, spearman, n = _corr(xs, ys)
    diffs = [float(x) - float(y) for x, y in metric_pairs if x is not None and y is not None]
    diff_mean = round(float(np.mean(diffs)), 6) if diffs else None
    diff_sd = round(float(np.std(diffs, ddof=1)), 6) if len(diffs) > 1 else None
    loa_low = loa_high = None
    if diff_mean is not None and diff_sd is not None:
        loa_low = round(diff_mean - 1.96 * diff_sd, 6)
        loa_high = round(diff_mean + 1.96 * diff_sd, 6)

    per_method = []
    for method_id in order:
        subset = _method_rows(rows, method_id)
        if not subset:
            continue
        px, sx, pn = _corr([row.get("cam_similarity") for row in subset],
                           [row.get("ecapa_similarity") for row in subset])
        per_method.append({"method_id": method_id,
                           "method_label": _method_label(rows, method_id),
                           "n": pn, "pearson": px, "spearman": sx})

    centered_x, centered_y = [], []
    for method_id in order:
        subset = [row for row in _method_rows(rows, method_id)
                  if row.get("cam_similarity") is not None
                  and row.get("ecapa_similarity") is not None]
        if len(subset) < 2:
            continue
        cam_mean = float(np.mean([row["cam_similarity"] for row in subset]))
        ecapa_mean = float(np.mean([row["ecapa_similarity"] for row in subset]))
        for row in subset:
            centered_x.append(float(row["cam_similarity"]) - cam_mean)
            centered_y.append(float(row["ecapa_similarity"]) - ecapa_mean)
    centered_pearson, centered_spearman, centered_n = _corr(centered_x, centered_y)

    cam_means = {}
    ecapa_means = {}
    for method_id in order:
        subset = _method_rows(rows, method_id)
        if not subset:
            continue
        cam_means[method_id] = _mean_std(row.get("cam_similarity") for row in subset)[0]
        ecapa_means[method_id] = _mean_std(row.get("ecapa_similarity") for row in subset)[0]
    ids = [method for method in order if cam_means.get(method) is not None
           and ecapa_means.get(method) is not None]
    rank_pearson, rank_spearman, rank_n = _corr(
        [cam_means[method] for method in ids], [ecapa_means[method] for method in ids])

    direction = []
    for entry in paired_seedvc:
        cam_lo, cam_hi = entry.get("cam_similarity_ci_low"), entry.get("cam_similarity_ci_high")
        ecapa_lo, ecapa_hi = (entry.get("ecapa_similarity_ci_low"),
                              entry.get("ecapa_similarity_ci_high"))
        cam_sig = None if cam_lo is None or cam_hi is None else (cam_lo > 0 or cam_hi < 0)
        ecapa_sig = None if ecapa_lo is None or ecapa_hi is None else (ecapa_lo > 0 or ecapa_hi < 0)
        cam_dir = None if entry.get("cam_similarity_mean") is None else (
            "higher" if entry["cam_similarity_mean"] > 0 else "lower")
        ecapa_dir = None if entry.get("ecapa_similarity_mean") is None else (
            "higher" if entry["ecapa_similarity_mean"] > 0 else "lower")
        if cam_dir is None or ecapa_dir is None:
            conclusion = "n/a"
        elif cam_dir == ecapa_dir and cam_sig == ecapa_sig:
            conclusion = "consistent"
        elif cam_dir == ecapa_dir:
            conclusion = "same_direction_different_significance"
        else:
            conclusion = "direction_disagreement"
        direction.append({
            "method_id": entry["method_id"], "method_label": entry["method_label"],
            "cam_delta": entry.get("cam_similarity_mean"),
            "cam_ci_low": entry.get("cam_similarity_ci_low"),
            "cam_ci_high": entry.get("cam_similarity_ci_high"),
            "ecapa_delta": entry.get("ecapa_similarity_mean"),
            "ecapa_ci_low": entry.get("ecapa_similarity_ci_low"),
            "ecapa_ci_high": entry.get("ecapa_similarity_ci_high"),
            "cam_significant": cam_sig, "ecapa_significant": ecapa_sig,
            "conclusion": conclusion,
        })
    return {
        "overall": {"n": n, "pearson": pearson, "spearman": spearman,
                    "mean_diff": diff_mean, "diff_sd": diff_sd,
                    "loa_low": loa_low, "loa_high": loa_high},
        "within_method": {"n": centered_n, "pearson": centered_pearson,
                          "spearman": centered_spearman},
        "per_method": per_method,
        "method_mean_rank": {"n": rank_n, "pearson": rank_pearson, "spearman": rank_spearman},
        "direction_vs_seedvc": direction,
    }


def build_ablation(rows: list[dict], order: list[str], methods_cfg: list | None) -> dict:
    cell_ids = [method for method in ("nort_cfg", "nort_smooth21", "rt_only",
                                      "rt_smooth21_fixed", "smooth21") if method in order]
    cells = []
    for method_id in cell_ids:
        subset = _method_rows(rows, method_id)
        if not subset:
            continue
        entry = {"method_id": method_id,
                 "method_label": ABLATION_LABELS.get(method_id, _method_label(rows, method_id)),
                 "n": len(subset),
                 "corpus_wer": _corpus_stats(subset)["corpus_wer"]}
        for key in ("cam_similarity", "ecapa_similarity", "wer", "clipped_ratio_pct",
                    "vocoder_preclamp_peak_max", "output_lufs"):
            entry[key] = _t_summary(row.get(key) for row in subset)
        cells.append(entry)

    maps = {method: {row["sample_id"]: row for row in _method_rows(rows, method)}
            for method in order}
    contrasts = []
    for plus, minus, label in ABLATION_CONTRASTS:
        if plus not in maps or minus not in maps:
            continue
        for key in ("cam_similarity", "ecapa_similarity", "wer"):
            result = _paired(_method_rows(rows, plus), _method_rows(rows, minus), key)
            result.pop("_diffs", None)
            entry = {"contrast": label, "label_en": CONTRAST_EN.get(label, label),
                     "plus": plus, "minus": minus, "metric": key}
            entry.update(result)
            contrasts.append(entry)
        stats_plus = _corpus_stats(_method_rows(rows, plus))
        stats_minus = _corpus_stats(_method_rows(rows, minus))
        if stats_plus["corpus_wer"] is not None and stats_minus["corpus_wer"] is not None:
            low, high = _bootstrap_corpus_diff(_method_rows(rows, plus), _method_rows(rows, minus))
            contrasts.append({
                "contrast": label, "label_en": CONTRAST_EN.get(label, label),
                "plus": plus, "minus": minus, "metric": "corpus_wer",
                "n": len(set(maps[plus]) & set(maps[minus])),
                "mean": round(stats_plus["corpus_wer"] - stats_minus["corpus_wer"], 6),
                "ci_low": low, "ci_high": high, "p": None, "dz": None,
                "positive": None, "negative": None, "zero": None,
            })

    label, terms = ABLATION_INTERACTION
    if not {method for method, _ in terms}.issubset(maps):
        return {"cells": cells, "contrasts": contrasts}
    ids = sorted(set.intersection(*(set(maps[method]) for method, _ in terms)))
    for key in ("cam_similarity", "ecapa_similarity", "wer"):
        diffs = []
        for sample_id in ids:
            total = 0.0
            valid = True
            for method, sign in terms:
                value = maps[method].get(sample_id, {}).get(key)
                if value is None:
                    valid = False
                    break
                total += sign * float(value)
            if valid:
                diffs.append(total)
        result = _t_interval(diffs)
        result.pop("_diffs", None)
        contrasts.append({"contrast": label, "label_en": CONTRAST_EN.get(label, label),
                          "plus": "+".join(
            f"{sign:+d}*{method}" for method, sign in terms), "minus": None,
            "metric": key, **result})
    low, high = _bootstrap_corpus_diff([], [], terms=terms, rows_map=maps)
    point_terms = 0.0
    for method, sign in terms:
        value = _corpus_stats(_method_rows(rows, method))["corpus_wer"]
        if value is None:
            point_terms = None
            break
        point_terms += sign * value
    contrasts.append({
        "contrast": label, "label_en": CONTRAST_EN.get(label, label),
        "plus": "+".join(f"{sign:+d}*{method}" for method, sign in terms),
        "minus": None, "metric": "corpus_wer", "n": len(ids),
        "mean": round(point_terms, 6) if point_terms is not None else None,
        "ci_low": low, "ci_high": high, "p": None, "dz": None,
        "positive": None, "negative": None, "zero": None,
    })
    return {"cells": cells, "contrasts": contrasts}


def build_clip_analysis(study_dir: Path) -> dict | None:
    csv_path = Path(study_dir) / "clip_study.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows = []
    for row in raw_rows:
        if row.get("metric_status") != "ok":
            continue
        item = {}
        for key, value in row.items():
            if key in ("method_id", "method_label", "sample_id", "control", "control_kind",
                       "control_description", "gender", "speaker_id"):
                item[key] = value
            elif key in ("limiter", "ar_target_used", "cfm_zero_condition_effective"):
                item[key] = value
            else:
                try:
                    item[key] = float(value)
                except (TypeError, ValueError):
                    item[key] = value
        if item.get("source_lufs") is not None and item.get("output_lufs") is not None:
            item["lufs_abs_error"] = abs(item["output_lufs"] - item["source_lufs"])
        rows.append(item)

    controls = list(dict.fromkeys(row["control"] for row in rows))
    methods = list(dict.fromkeys(row["method_id"] for row in rows))
    summary = []
    for method in methods:
        method_rows = [row for row in rows if row["method_id"] == method]
        for control in controls:
            subset = [row for row in method_rows if row["control"] == control]
            if not subset:
                continue
            entry = {"method_id": method, "control": control, "n": len(subset)}
            for key in ("clipped_ratio", "cam_similarity", "ecapa_similarity", "wer",
                        "output_lufs", "lufs_abs_error", "control_peak",
                        "control_pre_export_abs_gt1_ratio", "gain_applied_db"):
                entry[key] = _t_summary(row.get(key) for row in subset)
            entry["corpus_wer"] = _corpus_stats(subset)["corpus_wer"]
            summary.append(entry)
        official_by_sample = {}
        for row in method_rows:
            if row.get("official_cam_similarity") is not None:
                official_by_sample.setdefault(row["sample_id"], row)
        official = [official_by_sample[sample_id] for sample_id in sorted(official_by_sample)]
        if official:
            entry = {"method_id": method, "control": "official", "n": len(official)}
            for key, source_key in (("clipped_ratio", "official_clipped_ratio"),
                                    ("cam_similarity", "official_cam_similarity"),
                                    ("ecapa_similarity", "official_ecapa_similarity"),
                                    ("wer", "official_wer"),
                                    ("output_lufs", "official_output_lufs")):
                entry[key] = _t_summary(row.get(source_key) for row in official)
            entry["lufs_abs_error"] = _t_summary(
                abs(row.get("official_output_lufs") - row.get("source_lufs"))
                for row in official if row.get("official_output_lufs") is not None
                and row.get("source_lufs") is not None)
            entry["corpus_wer"] = round(
                sum(row.get("official_substitutions", 0) + row.get("official_deletions", 0)
                    + row.get("official_insertions", 0) for row in official)
                / max(sum(row.get("official_ref_words", 0) for row in official), 1), 6)
            entry["control_peak"] = {"mean": None}
            summary.append(entry)

    paired = []
    for method in methods:
        method_rows = [row for row in rows if row["method_id"] == method]
        raw = {row["sample_id"]: row for row in method_rows if row["control"] == "raw"}
        for control in controls:
            if control == "raw":
                continue
            subset = {row["sample_id"]: row for row in method_rows if row["control"] == control}
            ids = sorted(set(subset) & set(raw))
            if not ids:
                continue
            entry = {"method_id": method, "control": control, "n": len(ids)}
            for key in ("clipped_ratio", "cam_similarity", "ecapa_similarity", "wer",
                        "output_lufs", "lufs_abs_error"):
                diffs = []
                for sample_id in ids:
                    a, b = subset[sample_id].get(key), raw[sample_id].get(key)
                    if a is not None and b is not None:
                        diffs.append(float(a) - float(b))
                entry[key] = _t_interval(diffs)
            paired.append(entry)

    diagnostics = []
    for row in rows:
        if row["control"] != "raw":
            continue
        diagnostics.append({
            "method_id": row["method_id"], "sample_id": row["sample_id"],
            "unclamped_peak": row.get("unclamped_peak"),
            "unclamped_abs_gt1_ratio": row.get("unclamped_abs_gt1_ratio"),
            "vocoder_preclamp_peak_max": row.get("vocoder_preclamp_peak_max"),
            "official_clipped_ratio": row.get("official_clipped_ratio"),
            "official_output_lufs": row.get("official_output_lufs"),
            "source_lufs": row.get("source_lufs"),
            "source_gain_db": (row.get("official_output_lufs") - row.get("source_lufs"))
            if row.get("official_output_lufs") is not None and row.get("source_lufs") is not None else None,
        })
    peaks = [d["unclamped_peak"] for d in diagnostics if d["unclamped_peak"] is not None]
    clips = [d["official_clipped_ratio"] for d in diagnostics if d["official_clipped_ratio"] is not None]
    peak_clip_corr = None
    if len(peaks) >= 3 and len(peaks) == len(clips) and np.std(peaks) > 0 and np.std(clips) > 0:
        peak_clip_corr = round(float(np.corrcoef(peaks, clips)[0, 1]), 6)
    lufs_deltas = [d["source_gain_db"] for d in diagnostics if d["source_gain_db"] is not None]

    clamp_check = {}
    for method in methods:
        method_rows = [row for row in rows if row["method_id"] == method
                       and row["control"] == "clamp_full"]
        for key in ("cam_similarity", "ecapa_similarity", "wer", "clipped_ratio"):
            diffs = []
            for row in method_rows:
                a, b = row.get(key), row.get(f"official_{key}")
                if a is not None and b is not None:
                    diffs.append(abs(float(a) - float(b)))
            if diffs:
                clamp_check[f"{method}:{key}"] = round(max(diffs), 6)

    return {
        "dir": str(study_dir),
        "methods": methods,
        "controls": controls,
        "n_rows": len(rows),
        "summary": summary,
        "paired_vs_raw": paired,
        "diagnostics": diagnostics,
        "peak_clip_correlation": peak_clip_corr,
        "official_lufs_delta_mean": round(float(np.mean(lufs_deltas)), 6) if lufs_deltas else None,
        "clamp_full_max_abs_diff": clamp_check,
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _flatten_method_stats(stats: dict) -> list[dict]:
    rows = []
    for entry in stats["method_stats"]:
        for key, label, _ in METRICS:
            summary = entry.get(key) or {}
            rows.append({
                "method_id": entry["method_id"], "method_label": entry["method_label"],
                "n": entry["n"], "metric": key, "metric_label": label,
                "mean": summary.get("mean"), "std": summary.get("std"),
                "ci_low": summary.get("ci_low"), "ci_high": summary.get("ci_high"),
            })
        rows.append({
            "method_id": entry["method_id"], "method_label": entry["method_label"],
            "n": entry["n"], "metric": "corpus_wer", "metric_label": "语料级 WER",
            "mean": entry.get("corpus_wer"), "std": None,
            "ci_low": entry.get("corpus_ci_low"), "ci_high": entry.get("corpus_ci_high"),
        })
    return rows


def _flatten_ablation_cells(cells: list[dict]) -> list[dict]:
    rows = []
    for entry in cells:
        for key in ("cam_similarity", "ecapa_similarity", "wer", "clipped_ratio_pct",
                    "vocoder_preclamp_peak_max", "output_lufs"):
            summary = entry.get(key) or {}
            rows.append({
                "method_id": entry["method_id"], "method_label": entry["method_label"],
                "n": entry["n"], "metric": key,
                "mean": summary.get("mean"), "std": summary.get("std"),
                "ci_low": summary.get("ci_low"), "ci_high": summary.get("ci_high"),
                "corpus_wer": entry.get("corpus_wer"),
            })
    return rows


def _flatten_agreement(agreement: dict) -> list[dict]:
    rows = [{"scope": "all_rows", "method_id": None, "n": agreement["overall"]["n"],
             "pearson": agreement["overall"]["pearson"],
             "spearman": agreement["overall"]["spearman"],
             "mean_cam_minus_ecapa": agreement["overall"]["mean_diff"],
             "diff_sd": agreement["overall"]["diff_sd"],
             "loa_low": agreement["overall"]["loa_low"],
             "loa_high": agreement["overall"]["loa_high"]}]
    rows.append({"scope": "within_method_centered", "method_id": None,
                 "n": agreement["within_method"]["n"],
                 "pearson": agreement["within_method"]["pearson"],
                 "spearman": agreement["within_method"]["spearman"],
                 "mean_cam_minus_ecapa": None, "diff_sd": None,
                 "loa_low": None, "loa_high": None})
    for entry in agreement["per_method"]:
        rows.append({"scope": "per_method", "method_id": entry["method_id"],
                     "n": entry["n"], "pearson": entry["pearson"],
                     "spearman": entry["spearman"], "mean_cam_minus_ecapa": None,
                     "diff_sd": None, "loa_low": None, "loa_high": None})
    rows.append({"scope": "method_mean_rank", "method_id": None,
                 "n": agreement["method_mean_rank"]["n"],
                 "pearson": agreement["method_mean_rank"]["pearson"],
                 "spearman": agreement["method_mean_rank"]["spearman"],
                 "mean_cam_minus_ecapa": None, "diff_sd": None,
                 "loa_low": None, "loa_high": None})
    return rows


def _write_figures(analysis_dir: Path, stats: dict, clip: dict | None) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = analysis_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    order = [entry["method_id"] for entry in stats["method_stats"]]
    labels = [entry["method_label"] for entry in stats["method_stats"]]
    colors = [COLORS.get(method, "#64748b") for method in order]

    # 1. Method means with 95% CI
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, (key, title) in zip(axes, (("cam_similarity", "CAM++ source-output similarity ↓"),
                                       ("ecapa_similarity", "ECAPA source-output similarity ↓"),
                                       ("wer", "Whisper WER ↓"))):
        means = [entry[key]["mean"] if entry[key]["mean"] is not None else 0.0
                 for entry in stats["method_stats"]]
        half = [(entry[key]["mean"] - entry[key]["ci_low"]) if entry[key]["mean"] is not None else 0.0
                for entry in stats["method_stats"]]
        bars = ax.bar(range(len(order)), means, yerr=half, capsize=3, color=colors, alpha=0.87)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=6.5)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean * 1.01 + 0.01,
                    f"{mean:.3f}", ha="center", va="bottom", fontsize=6)
    fig.suptitle("Method means with 95%% t-CI (n = %d samples)"
                 % (stats["method_stats"][0]["n"] if stats["method_stats"] else 0),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = fig_dir / "method_ci.png"
    fig.savefig(out, dpi=135)
    plt.close(fig)
    figures.append(out)

    # 2. Paired deltas vs Seed-VC
    seedvc = stats["paired"].get("seedvc") or []
    if seedvc:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        for ax, (key, title) in zip(axes, (("cam_similarity", "ΔCAM++ (method - Seed-VC)"),
                                           ("ecapa_similarity", "ΔECAPA (method - Seed-VC)"),
                                           ("wer", "ΔWER (method - Seed-VC)"))):
            entries = [entry for entry in seedvc
                       if entry.get(f"{key}_mean") is not None]
            ys = list(range(len(entries)))
            means = [entry[f"{key}_mean"] for entry in entries]
            low = [entry[f"{key}_mean"] - (entry[f"{key}_ci_low"]
                                           if entry.get(f"{key}_ci_low") is not None
                                           else entry[f"{key}_mean"]) for entry in entries]
            high = [(entry[f"{key}_ci_high"] if entry.get(f"{key}_ci_high") is not None
                     else entry[f"{key}_mean"]) - entry[f"{key}_mean"] for entry in entries]
            ax.errorbar(means, ys, xerr=[low, high], fmt="o", capsize=3, markersize=4,
                        color="#1e293b", ecolor="#64748b")
            ax.axvline(0, color="#b91c1c", linestyle="--", linewidth=1)
            ax.set_yticks(ys)
            ax.set_yticklabels([entry["method_label"] for entry in entries], fontsize=7)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=9)
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle("Paired differences vs Seed-VC Baseline with 95% t-CI "
                     "(negative = lower similarity / lower WER)", fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        out = fig_dir / "paired_deltas_vs_seedvc.png"
        fig.savefig(out, dpi=135)
        plt.close(fig)
        figures.append(out)

    # 3. CAM++ vs ECAPA agreement
    rows = stats["_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax = axes[0]
    for method in order:
        subset = [row for row in rows if row["method_id"] == method
                  and row.get("cam_similarity") is not None
                  and row.get("ecapa_similarity") is not None]
        if not subset:
            continue
        ax.scatter([row["cam_similarity"] for row in subset],
                   [row["ecapa_similarity"] for row in subset],
                   s=16, alpha=0.65, color=COLORS.get(method, "#64748b"),
                   label=stats["stats_by_method"][method]["method_label"])
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", linewidth=1)
    ax.set_xlabel("CAM++ similarity")
    ax.set_ylabel("ECAPA similarity")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.set_title("Per-utterance agreement (n=%d)" % stats["agreement"]["overall"]["n"],
                 fontsize=9)
    ax.legend(fontsize=5.5, loc="upper left", ncol=2)
    ax = axes[1]
    diffs = [row["cam_similarity"] - row["ecapa_similarity"] for row in rows
             if row.get("cam_similarity") is not None and row.get("ecapa_similarity") is not None]
    means = [(row["cam_similarity"] + row["ecapa_similarity"]) / 2 for row in rows
             if row.get("cam_similarity") is not None and row.get("ecapa_similarity") is not None]
    ax.scatter(means, diffs, s=16, alpha=0.6, color="#475569")
    overall = stats["agreement"]["overall"]
    if overall["mean_diff"] is not None:
        ax.axhline(overall["mean_diff"], color="#1d4ed8", linewidth=1,
                   label=f"mean {overall['mean_diff']:+.3f}")
        if overall["loa_low"] is not None:
            ax.axhline(overall["loa_low"], color="#b91c1c", linestyle="--", linewidth=1,
                       label=f"LoA {overall['loa_low']:+.3f}")
            ax.axhline(overall["loa_high"], color="#b91c1c", linestyle="--", linewidth=1,
                       label=f"LoA {overall['loa_high']:+.3f}")
    ax.set_xlabel("(CAM++ + ECAPA) / 2")
    ax.set_ylabel("CAM++ - ECAPA")
    ax.set_title("Bland-Altman: r=%.3f, ρ=%.3f" % (
        overall["pearson"] or 0.0, overall["spearman"] or 0.0), fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5)
    fig.suptitle("CAM++ vs ECAPA speaker-similarity agreement", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = fig_dir / "model_agreement.png"
    fig.savefig(out, dpi=135)
    plt.close(fig)
    figures.append(out)

    # 4. Ablation contrasts
    contrasts = stats["ablation"]["contrasts"]
    if contrasts:
        contrast_labels = list(dict.fromkeys(entry["contrast"] for entry in contrasts))
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
        for ax, (metric, title) in zip(axes, (("cam_similarity", "ΔCAM++"),
                                              ("ecapa_similarity", "ΔECAPA"),
                                              ("wer", "ΔWER"))):
            entries = [entry for entry in contrasts if entry["metric"] == metric
                       and entry.get("mean") is not None]
            if not entries:
                ax.set_title(f"{title} (n/a)", fontsize=9)
                continue
            ys = list(range(len(entries)))
            means = [entry["mean"] for entry in entries]
            low = [entry["mean"] - (entry["ci_low"] if entry.get("ci_low") is not None
                                    else entry["mean"]) for entry in entries]
            high = [(entry["ci_high"] if entry.get("ci_high") is not None
                     else entry["mean"]) - entry["mean"] for entry in entries]
            ax.errorbar(means, ys, xerr=[low, high], fmt="o", capsize=3, markersize=4,
                        color="#111827", ecolor="#6b7280")
            ax.axvline(0, color="#b91c1c", linestyle="--", linewidth=1)
            ax.set_yticks(ys)
            ax.set_yticklabels([entry.get("label_en") or entry["contrast"] for entry in entries],
                               fontsize=6.5)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=9)
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle("A095 2x2 ablation contrasts with 95% t-CI", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        out = fig_dir / "ablation_contrasts.png"
        fig.savefig(out, dpi=135)
        plt.close(fig)
        figures.append(out)

    # 5. Clip study controls
    if clip:
        clip_summary = clip["summary"]
        controls = clip["controls"]
        methods = clip["methods"]
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
        specs = [("cam_similarity", "CAM++ similarity"), ("ecapa_similarity", "ECAPA similarity"),
                 ("clipped_ratio", "PCM16 clipping ratio"), ("lufs_abs_error", "|output - source| LUFS")]
        for ax, (key, title) in zip(axes.ravel(), specs):
            width = 0.8 / max(len(methods), 1)
            for index, method in enumerate(methods):
                entries = [entry for entry in clip_summary
                           if entry["method_id"] == method and entry["control"] in controls]
                by_control = {entry["control"]: entry for entry in entries}
                xs, means, half = [], [], []
                for control_index, control in enumerate(controls):
                    entry = by_control.get(control)
                    if not entry or entry.get(key, {}).get("mean") is None:
                        continue
                    xs.append(control_index + (index - (len(methods) - 1) / 2) * width)
                    means.append(entry[key]["mean"])
                    half.append(entry[key]["mean"] - entry[key]["ci_low"]
                                if entry[key].get("ci_low") is not None else 0.0)
                ax.bar(xs, means, width=width, yerr=half, capsize=2,
                       label=method, alpha=0.8)
            ax.set_xticks(range(len(controls)))
            ax.set_xticklabels(controls, rotation=20, ha="right", fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.grid(axis="y", alpha=0.25)
        axes[0][0].legend(fontsize=7)
        fig.suptitle("Clipping control study: privacy / content / level (6 samples x 2 methods)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = fig_dir / "clip_controls.png"
        fig.savefig(out, dpi=135)
        plt.close(fig)
        figures.append(out)
    return figures


def _completeness_markdown(report: dict) -> list[str]:
    lines = ["## 1. 完整性与一致性核验", ""]
    lines.append(f"- 期望网格：{report['expected']['methods']} 方法 × "
                 f"{report['expected']['samples']} 样本 = {report['expected']['pairs']} 对；"
                 f"其中推理 {report['expected']['inference']} 次、Original 对照 "
                 f"{report['expected']['original']} 条。")
    lines.append(f"- 实际成功：{report['observed']['pairs_ok']} 对"
                 f"（推理 {report['observed']['inference_ok']}、Original "
                 f"{report['observed']['original_ok']}）；runs.jsonl 记录 "
                 f"{report['observed']['run_records']} 条，其中错误 "
                 f"{report['observed']['run_errors']} 条，已覆盖 "
                 f"{report['observed']['run_errors_superseded']} 条。")
    lines.append(f"- 总体判定：**{report['overall'].upper()}**")
    lines.append("")
    lines.append("| 检查 | 结果 | 说明 |")
    lines.append("| --- | --- | --- |")
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        detail = str(check["detail"]).replace("|", "\\|")
        lines.append(f"| {check['name']} | {status} | {detail} |")
    clip = report.get("clip_study") or {}
    if clip.get("status") == "not_run":
        lines.append("| clip_study | N/A | 尚未运行削波控制实验。 |")
    else:
        lines.append(f"| clip_study | {clip.get('status', '?').upper()} | "
                     f"{clip.get('rows', 0)} 行，{len(clip.get('samples', []))} 样本 × "
                     f"{len(clip.get('methods', []))} 方法 × {len(clip.get('controls', []))} 控制；"
                     f"问题：{'；'.join(clip.get('issues') or ['无'])} |")
    lines.append("")
    failed = [check for check in report["checks"] if not check["passed"]]
    if failed:
        lines.append("**未通过项细节：**")
        lines.append("")
        for check in failed:
            lines.append(f"- `{check['name']}`：{check['detail']}")
            for key in ("missing", "duplicates", "unresolved", "errors", "issues",
                        "mismatches", "missing_raw", "missing_meta", "missing_sidecars"):
                if check.get(key):
                    lines.append(f"  - {key}: `{json.dumps(check[key], ensure_ascii=False)[:600]}`")
        lines.append("")
    return lines


def _stats_markdown(stats: dict) -> list[str]:
    lines = ["## 2. 方法级汇总与 95% 置信区间", ""]
    lines.append("区间为逐句指标的 t 分布 95% CI；语料级 WER 的区间来自按样本（即说话人）"
                 "重采样的 bootstrap（2000 次）。")
    lines.append("")
    lines.append("| 方法 | n | CAM++ ↓ | ECAPA ↓ | WER ↓ | 语料 WER ↓ | 时长比 | 削波 % ↓ | LUFS |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in stats["method_stats"]:
        def cell(key):
            summary = entry[key]
            return _fmt_msd_ci(summary)
        lines.append(
            f"| {entry['method_label']} | {entry['n']} | {cell('cam_similarity')} | "
            f"{cell('ecapa_similarity')} | {cell('wer')} | "
            f"{_fmt(entry['corpus_wer'])} "
            f"[{_fmt(entry['corpus_ci_low'])}, {_fmt(entry['corpus_ci_high'])}] | "
            f"{cell('duration_ratio')} | {cell('clipped_ratio_pct')} | "
            f"{cell('output_lufs')} |")
    lines.append("")
    lines.append("表内格式为均值 ± 标准差 [95% CI]；语料 WER 的区间为按样本重采样的 bootstrap CI。")
    lines.append("")

    for reference, title in (("original", "相对 Original"),
                             ("seedvc", "相对 Seed-VC Baseline")):
        entries = stats["paired"].get(reference) or []
        if not entries:
            continue
        lines.append(f"### 配对差异（{title}，method − reference）")
        lines.append("")
        lines.append("| 方法 | ΔCAM++ [95% CI] | ΔECAPA [95% CI] | ΔWER [95% CI] | "
                     "Δ语料 WER [95% CI] | Δ削波 pp [95% CI] | p (CAM++) | dz (CAM++) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for entry in entries:
            def ci(key):
                if entry.get(f"{key}_mean") is None:
                    return "n/a"
                return (f"{entry[f'{key}_mean']:+.3f} "
                        f"[{entry[f'{key}_ci_low']:+.3f}, {entry[f'{key}_ci_high']:+.3f}]")
            corpus = entry.get("corpus_wer_diff")
            corpus_text = ("n/a" if corpus is None else
                           f"{corpus:+.3f} [{_fmt(entry.get('corpus_wer_ci_low'))}, "
                           f"{_fmt(entry.get('corpus_wer_ci_high'))}]")
            lines.append(f"| {entry['method_label']} | {ci('cam_similarity')} | "
                         f"{ci('ecapa_similarity')} | {ci('wer')} | {corpus_text} | "
                         f"{ci('clipped_ratio_pct')} | "
                         f"{_fmt_p(entry.get('cam_similarity_p'))} | "
                         f"{_fmt(entry.get('cam_similarity_dz'))} |")
        lines.append("")
        lines.append("差值列中的正负号统一为 method − reference；CAM++/ECAPA/WER 越低越好。"
                     "配对 t 检验未做多重比较校正，属于探索性分析。")
        lines.append("")
    return lines


def _sample_pairs_markdown(stats: dict) -> list[str]:
    rows = [row for row in stats.get("_rows", []) if row.get("metric_status") == "ok"]
    by = {(row["method_id"], row["sample_id"]): row for row in rows}
    sample_ids = [sample for sample in stats.get("sample_order", [])
                  if ("smooth21", sample) in by and ("seedvc", sample) in by]
    if not sample_ids:
        return []

    def triplet(a, b, digits=3):
        if a is None or b is None:
            return "n/a"
        return f"{a:.{digits}f}/{b:.{digits}f}/{a - b:+.{digits}f}"

    lines = ["### 逐样本配对明细（Smooth-21 / Seed-VC / Δ）", "",
             "| 样本 | 性别 | CAM++ | ECAPA | WER | 削波 pp |",
             "| --- | --- | --- | --- | --- | --- |"]
    for sample in sample_ids:
        smooth = by[("smooth21", sample)]
        base = by[("seedvc", sample)]
        lines.append(
            f"| {sample} | {smooth.get('gender', '')} | "
            f"{triplet(smooth.get('cam_similarity'), base.get('cam_similarity'))} | "
            f"{triplet(smooth.get('ecapa_similarity'), base.get('ecapa_similarity'))} | "
            f"{triplet(smooth.get('wer'), base.get('wer'))} | "
            f"{triplet(smooth.get('clipped_ratio_pct'), base.get('clipped_ratio_pct'), 2)} |")
    lines.append("")
    lines.append("格式为 Smooth-21 / Seed-VC / Δ（Δ = Smooth-21 − Seed-VC）；"
                 "正 ΔCAM++/ΔECAPA 表示更像源说话人（隐私保护可能更弱）。"
                 "全部方法的逐样本明细见 `paired_samples_vs_seedvc.csv` 与 "
                 "`paired_samples_vs_original.csv`。")
    lines.append("")
    return lines


def _agreement_markdown(stats: dict) -> list[str]:
    agreement = stats["agreement"]
    lines = ["## 3. CAM++ 与 ECAPA 评价一致性", ""]
    overall = agreement["overall"]
    lines.append(f"- 分析范围：{len(agreement['per_method'])} 个推理方法的 {overall['n']} 条逐句指标；"
                 "Original 为源文件字节复制（两模型自比恒为 1），不参与相关分析。")
    lines.append(f"- 全部逐句指标：Pearson r = {_fmt(overall['pearson'])}，"
                 f"Spearman ρ = {_fmt(overall['spearman'])}。总体相关包含方法间差异，"
                 "方法内逐句相关见下表。")
    within = agreement["within_method"]
    lines.append(f"- 去除各方法均值后的合并相关：Pearson r = {_fmt(within['pearson'])}，"
                 f"Spearman ρ = {_fmt(within['spearman'])}（n={within['n']}），"
                 "该值只反映同一方法内样本排序的一致性。")
    lines.append(f"- 两模型差值（CAM++ − ECAPA）：均值 {_fmt(overall['mean_diff'])}，"
                 f"95% 一致性界限 [{_fmt(overall['loa_low'])}, {_fmt(overall['loa_high'])}]。")
    lines.append(f"- 方法均值排序一致性：{agreement['method_mean_rank']['n']} 个方法，"
                 f"Pearson r = {_fmt(agreement['method_mean_rank']['pearson'])}，"
                 f"Spearman ρ = {_fmt(agreement['method_mean_rank']['spearman'])}。")
    lines.append("")
    lines.append("各方法内部逐句相关：")
    lines.append("")
    lines.append("| 方法 | n | Pearson | Spearman |")
    lines.append("| --- | --- | --- | --- |")
    for entry in agreement["per_method"]:
        lines.append(f"| {entry['method_label']} | {entry['n']} | "
                     f"{_fmt(entry['pearson'])} | {_fmt(entry['spearman'])} |")
    lines.append("")
    if agreement["direction_vs_seedvc"]:
        lines.append("相对 Seed-VC 的隐私方向一致性（负值 = 更不像源说话人）：")
        lines.append("")
        lines.append("| 方法 | ΔCAM++ | ΔECAPA | CAM++ 显著 | ECAPA 显著 | 结论 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in agreement["direction_vs_seedvc"]:
            lines.append(
                f"| {entry['method_label']} | {_fmt(entry['cam_delta'])} "
                f"[{_fmt(entry['cam_ci_low'])}, {_fmt(entry['cam_ci_high'])}] | "
                f"{_fmt(entry['ecapa_delta'])} "
                f"[{_fmt(entry['ecapa_ci_low'])}, {_fmt(entry['ecapa_ci_high'])}] | "
                f"{entry['cam_significant']} | {entry['ecapa_significant']} | "
                f"{entry['conclusion']} |")
        lines.append("")
        lines.append("`consistent` 表示两模型点估计方向相同且显著性判断一致；"
                     "`direction_disagreement` 表示方向相反。显著性基于 95% CI 是否跨 0，"
                     "不是对两模型差值本身的检验。")
        lines.append("")
    return lines


def _ablation_markdown(stats: dict) -> list[str]:
    ablation = stats["ablation"]
    if not ablation["cells"]:
        return []
    lines = ["## 4. 两阶段消融（2×2 + 完整方法）", ""]
    lines.append("2×2 单元固定 s2=3.0、`smooth` 投影与 kernel 21；RT 指 AR 使用随机外部目标，"
                 "No-RT 指 AR 无外部目标。投影项由 scale1=0（权重为 0，等价关闭）"
                 "与 scale1=1.0（开启）切换。`smooth21`（1.1/2.8）是论文最终调优系数下的"
                 "完整方法，仅作参考。")
    lines.append("")
    lines.append("| 单元 | n | CAM++ ↓ | ECAPA ↓ | WER ↓ | 语料 WER ↓ |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for entry in ablation["cells"]:
        label = str(entry["method_label"]).replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {label} | {entry['n']} | {_fmt_ci(entry['cam_similarity'])} | "
                     f"{_fmt_ci(entry['ecapa_similarity'])} | {_fmt_ci(entry['wer'])} | "
                     f"{_fmt(entry['corpus_wer'])} |")
    lines.append("")
    lines.append("配对对照（Δ = plus − minus；负值表示 plus 的相似度/WER 更低）：")
    lines.append("")
    lines.append("| 对照 | 指标 | n | Δ [95% CI] | p | Cohen's dz |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for entry in ablation["contrasts"]:
        interval = (f"{entry['mean']:+.3f} [{entry['ci_low']:+.3f}, {entry['ci_high']:+.3f}]"
                    if entry.get("mean") is not None and entry.get("ci_low") is not None
                    else "n/a")
        lines.append(f"| {entry['contrast']} | {entry['metric']} | {entry.get('n', 'n/a')} | "
                     f"{interval} | {_fmt_p(entry.get('p'))} | {_fmt(entry.get('dz'))} |")
    lines.append("")
    lines.append("语料 WER 对照使用配对样本 bootstrap 区间，未报告 t 检验 p 值。"
                 "交互效应为 (RT+投影项 − No-RT+投影项) − (RT+无投影项 − No-RT+无投影项)。")
    lines.append("")
    return lines


def _clip_markdown(clip: dict | None) -> list[str]:
    if not clip:
        return ["## 5. 削波控制实验", "", "尚未运行削波控制实验。", ""]
    lines = ["## 5. 削波控制实验", ""]
    lines.append(f"- 研究目录：`{clip['dir']}`")
    lines.append(f"- 样本 {len({d['sample_id'] for d in clip['diagnostics']})} 条，"
                 f"方法 {', '.join(clip['methods'])}；控制条件 {', '.join(clip['controls'])}。")
    peaks = [d["unclamped_peak"] for d in clip["diagnostics"] if d["unclamped_peak"] is not None]
    if peaks:
        lines.append(f"- 关闭声码器 clamp 后，unclamped peak 均值 {np.mean(peaks):.3f}，"
                     f"范围 {min(peaks):.3f}–{max(peaks):.3f}；"
                     f"unclamped peak 与官方 PCM16 削波率的逐条相关 r = "
                     f"{_fmt(clip['peak_clip_correlation'])}。")
    if clip["official_lufs_delta_mean"] is not None:
        lines.append(f"- 官方输出相对源语音的 LUFS 差值均值 "
                     f"{clip['official_lufs_delta_mean']:+.2f} dB。")
    lines.append("")
    lines.append("控制条件汇总（跨样本均值；括号内为 95% CI）：")
    lines.append("")
    lines.append("| 方法 | 控制 | n | CAM++ ↓ | ECAPA ↓ | WER ↓ | 削波 % ↓ | 输出 LUFS | |LUFS−源| |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in clip["summary"]:
        lines.append(
            f"| {entry['method_id']} | {entry['control']} | {entry['n']} | "
            f"{_fmt_ci(entry['cam_similarity'])} | {_fmt_ci(entry['ecapa_similarity'])} | "
            f"{_fmt_ci(entry['wer'])} | "
            f"{_fmt(entry['clipped_ratio']['mean'] * 100 if entry['clipped_ratio']['mean'] is not None else None, 2)} | "
            f"{_fmt_ci(entry['output_lufs'])} | {_fmt_ci(entry['lufs_abs_error'])} |")
    lines.append("")
    lines.append("相对 `raw` 的配对变化（正 CAM++/ECAPA = 更像源说话人，可能意味着隐私保护变弱）：")
    lines.append("")
    lines.append("| 方法 | 控制 | n | ΔCAM++ | ΔECAPA | ΔWER | Δ削波 pp | Δ|LUFS−源| |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in clip["paired_vs_raw"]:
        def delta(key):
            result = entry[key]
            if result.get("mean") is None:
                return "n/a"
            return (f"{result['mean']:+.4f} "
                    f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]")
        clip_delta = entry["clipped_ratio"]
        clip_text = ("n/a" if clip_delta.get("mean") is None else
                     f"{clip_delta['mean'] * 100:+.2f} "
                     f"[{clip_delta['ci_low'] * 100:+.2f}, {clip_delta['ci_high'] * 100:+.2f}]")
        lines.append(f"| {entry['method_id']} | {entry['control']} | {entry['n']} | "
                     f"{delta('cam_similarity')} | {delta('ecapa_similarity')} | "
                     f"{delta('wer')} | {clip_text} | {delta('lufs_abs_error')} |")
    lines.append("")
    if clip.get("clamp_full_max_abs_diff"):
        lines.append("管线一致性：`clamp_full` 与官方输出的指标最大绝对差为 "
                     f"`{json.dumps(clip['clamp_full_max_abs_diff'], ensure_ascii=False)}`，"
                     "用于确认控制路径与官方 clamp 行为一致。")
        lines.append("")
    lines.append("注意：该实验为 "
                 f"{len({d['sample_id'] for d in clip['diagnostics']})} 条样本 × "
                 f"{len(clip['methods'])} 个方法，配对样本数有限，只用于定位与工程验证；"
                 "不能据此宣称在全体说话人上的隐私保护效果。")
    lines.append("")
    return lines


def _sampling_rate_markdown(report: dict) -> list[str]:
    clip = report.get("clip_study") or {}
    lines = ["## 6. 采样率修复核验", ""]
    lines.append("- 正式推理输出由官方管道产生，固定 22050 Hz；Original 为 16 kHz 源文件的字节复制。"
                 "本次核验逐文件读取音频头，并与 metrics.json 的 `output_sample_rate`、"
                 "`output_duration_sec` 交叉比对。")
    sr_check = next((check for check in report["checks"]
                     if check["name"] == "sample_rate_matches_metrics"), None)
    if sr_check:
        lines.append(f"- 结果：{'PASS' if sr_check['passed'] else 'FAIL'}；{sr_check['detail']}")
    lines.append(f"- 24000 Hz 输出检查："
                 f"{'PASS' if any(check['name'] == 'no_24k_outputs' and check['passed'] for check in report['checks']) else 'FAIL'}。")
    if clip.get("status") not in (None, "not_run"):
        lines.append(f"- 削波控制变体：{clip.get('rows', 0)} 行全部按原始输出的 22050 Hz 写入；"
                     f"采样率不一致 {len(clip.get('sr_mismatch') or [])} 条，"
                     f"时长不一致 {len(clip.get('duration_mismatch') or [])} 条；"
                     f"官方 metrics 哈希匹配：{clip.get('official_metrics_hash_match')}。")
        lines.append("- 早期采样率 bug 只影响 `amplitude.py` 的变体写出（曾硬编码 24000 Hz），"
                     "正式批量音频与指标不受影响；修复后 smoke 复测和正式 clip study 均已按 "
                     "22050 Hz 重新生成。")
    lines.append("")
    return lines


def _write_markdown(analysis_dir: Path, run_dir: Path, run_meta: dict, completeness: dict,
                    stats: dict, clip: dict | None, figures: list[Path]) -> Path:
    lines = ["# A095 正式实验最终科学性检查与结果分析", ""]
    lines.append(f"- run：`{run_meta.get('run_id')}`（`{run_dir}`）")
    lines.append(f"- 设备：`{run_meta.get('device_effective')}`；扩散步数：{run_meta.get('steps')}；"
                 f"种子：{run_meta.get('seed')}；样本数：{len(run_meta.get('samples', []))}。")
    lines.append(f"- 数据清单 sha256：`{run_meta.get('provenance', {}).get('manifest_sha256')}`；"
                 f"方法配置 sha256：`{run_meta.get('provenance', {}).get('methods_config_sha256')}`。")
    lines.append("- 本文件由 `python -m a095_experiments.cli analyze` 自动生成；"
                 "所有数值均来自该 run 的真实产物，不包含手工填入的结论。")
    lines.append("")
    lines.extend(_completeness_markdown(completeness))
    lines.extend(_stats_markdown(stats))
    lines.extend(_sample_pairs_markdown(stats))
    lines.extend(_agreement_markdown(stats))
    lines.extend(_ablation_markdown(stats))
    lines.extend(_clip_markdown(clip))
    lines.extend(_sampling_rate_markdown(completeness))
    if clip:
        clip_scope = (f"{len({d['sample_id'] for d in clip['diagnostics']})} 条样本 × "
                      f"{len(clip['methods'])} 个方法")
    else:
        clip_scope = "未运行或数据缺失"
    lines.extend([
        "## 7. 解释与局限",
        "",
        f"- 本 run 使用 {len(run_meta.get('samples', []))} 条样本；正式协议为 15 男 15 女共 30 条 "
        "dev-clean 完整句（5–10 秒）、30 名不同说话人。每条样本一个说话人，"
        "语料级指标按说话人聚类，但仍不能代表全部说话人、录音条件或语言。",
        "- 每个方法只使用一个随机种子（seed=1234）；AR/扩散采样不保证跨平台逐字节可复现，"
        "本报告不把单次运行当作重复实验。",
        "- CAM++/ECAPA 余弦相似度是客观代理，不是 ASV EER；Whisper WER 反映可懂度，"
        "不等同于主观听感或隐私强度。",
        f"- 削波控制实验覆盖 {clip_scope}，且幅值控制是独立工程改进，"
        "不属于论文方法；任何“改善”结论都受小样本限制，并需同时检查隐私代理指标是否变差。",
        "- 上述统计未做多重比较校正；报告的是效应量与 95% 区间，供后续更大规模实验设计参考。",
        "",
        "## 8. 产物",
        "",
        "- `completeness.json`：机器可读的完整性核验结果。",
        "- `method_stats.csv`、`paired_vs_original.csv`、`paired_vs_seedvc.csv`：均值/CI 与配对差异。",
        "- `paired_samples_vs_original.csv`、`paired_samples_vs_seedvc.csv`：逐样本配对明细（原值 + delta）。",
        "- `model_agreement.csv`、`model_agreement_directions.csv`：CAM++/ECAPA 一致性。",
        "- `ablation_cells.csv`、`ablation_contrasts.csv`：2×2 消融。",
        "- `clip_summary.csv`、`clip_paired_vs_raw.csv`、`clip_diagnostics.csv`：削波控制。",
        "- `figures/`：本报告引用的图。",
        "",
    ])
    for figure in figures:
        try:
            relative = figure.relative_to(analysis_dir)
        except ValueError:
            relative = figure
        lines.append(f"![{figure.stem}]({relative})")
        lines.append("")
    path = analysis_dir / "analysis.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_run(run_dir: Path, clip_dir: Path | None = None,
                out_dir: Path | None = None) -> Path:
    run_dir = Path(run_dir).resolve()
    run_meta = json.loads((run_dir / "run.json").read_text())
    metric_rows = json.loads((run_dir / "metrics.json").read_text())
    run_records = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text().splitlines()
                   if line.strip()]
    metrics_ok = [row for row in metric_rows if row.get("metric_status") == "ok"]

    methods_cfg = None
    config_path = Path(run_meta.get("methods_config", ""))
    if config_path.exists():
        try:
            _, methods_cfg = load_methods(config_path)
        except (OSError, json.JSONDecodeError, KeyError):
            methods_cfg = None

    study_dir = Path(clip_dir).resolve() if clip_dir else run_dir / "clip_study"
    analysis_dir = Path(out_dir).resolve() if out_dir else run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    completeness = audit_completeness(run_dir, run_meta, metric_rows, run_records,
                                      methods_cfg, study_dir)
    (analysis_dir / "completeness.json").write_text(
        json.dumps(completeness, ensure_ascii=False, indent=2))

    stats = build_statistics(run_meta, metric_rows, methods_cfg)
    stats["_rows"] = _with_derived(metrics_ok)
    _write_csv(analysis_dir / "method_stats.csv", _flatten_method_stats(stats))
    _write_csv(analysis_dir / "paired_vs_original.csv",
               stats["paired"].get("original", []))
    _write_csv(analysis_dir / "paired_vs_seedvc.csv",
               stats["paired"].get("seedvc", []))
    _write_csv(analysis_dir / "paired_samples_vs_original.csv",
               build_sample_pairs(stats["_rows"], "original"))
    _write_csv(analysis_dir / "paired_samples_vs_seedvc.csv",
               build_sample_pairs(stats["_rows"], "seedvc"))
    _write_csv(analysis_dir / "model_agreement.csv", _flatten_agreement(stats["agreement"]))
    _write_csv(analysis_dir / "model_agreement_directions.csv",
               stats["agreement"]["direction_vs_seedvc"])
    _write_csv(analysis_dir / "ablation_cells.csv", _flatten_ablation_cells(stats["ablation"]["cells"]))
    _write_csv(analysis_dir / "ablation_contrasts.csv", stats["ablation"]["contrasts"])

    clip = build_clip_analysis(study_dir)
    if clip:
        clip_summary_rows = []
        for entry in clip["summary"]:
            row = {"method_id": entry["method_id"], "control": entry["control"], "n": entry["n"],
                   "corpus_wer": entry.get("corpus_wer")}
            for key in ("clipped_ratio", "cam_similarity", "ecapa_similarity", "wer",
                        "output_lufs", "lufs_abs_error", "control_peak"):
                row[f"{key}_mean"] = entry[key].get("mean")
                row[f"{key}_ci_low"] = entry[key].get("ci_low")
                row[f"{key}_ci_high"] = entry[key].get("ci_high")
            clip_summary_rows.append(row)
        _write_csv(analysis_dir / "clip_summary.csv", clip_summary_rows)
        paired_rows = []
        for entry in clip["paired_vs_raw"]:
            row = {"method_id": entry["method_id"], "control": entry["control"],
                   "n": entry["n"]}
            for key in ("clipped_ratio", "cam_similarity", "ecapa_similarity", "wer",
                        "output_lufs", "lufs_abs_error"):
                for stat_key in ("mean", "ci_low", "ci_high", "p"):
                    row[f"{key}_{stat_key}"] = entry[key].get(stat_key)
            paired_rows.append(row)
        _write_csv(analysis_dir / "clip_paired_vs_raw.csv", paired_rows)
        _write_csv(analysis_dir / "clip_diagnostics.csv", clip["diagnostics"])

    figures = _write_figures(analysis_dir, stats, clip)
    path = _write_markdown(analysis_dir, run_dir, run_meta, completeness, stats, clip, figures)
    return path
