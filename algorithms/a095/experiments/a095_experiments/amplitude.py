"""Controlled clipping diagnosis and adaptive amplitude control (experiment-only).

The official pipeline hard-clamps BigVGAN output to [-1, 1] inside the vocoder
(``use_tanh_at_final=False``). This module regenerates a fixed subset with that
clamp disabled (the only changed variable), applies post-vocoder amplitude
controls to the untouched float waveform, and evaluates every variant with the
same metrics. Official clamped outputs are never overwritten.
"""
from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from .metrics import MetricComputer, float_stats, integrated_lufs, sha256_file
from .methods import Method, load_methods
from .paths import DATA_DIR
from .prepare_data import sha256_file as sha256_file_prepare
from .runner import _pick_random_target, _run_job, _select_samples

CEILING = 0.99
LOOKAHEAD_MS = 5.0
RELEASE_MS = 40.0

CONTROL_DESCRIPTIONS = {
    "raw": ("diagnostic", "不削波、不缩放的原始 float 波形；仅用于定位与对照"),
    "clamp_full": ("diagnostic", "对拼接后的完整波形做一次性 ±1 硬截断；用于比较逐块 clamp 与整段 clamp"),
    "peak_norm": ("control", "峰值安全：仅当 |x|max > 0.99 时按 0.99/peak 缩放"),
    "limiter": ("control", "5 ms 前瞻 / 40 ms 释放的限幅器，阈值 0.99，不改变整体增益"),
    "loudness_match": ("reference", "整体增益匹配源语音 LUFS，不做峰值保护；用于展示单纯响度匹配的风险"),
    "loudness_peak": ("control", "自适应增益：匹配源语音 LUFS，并以 0.99 峰值上限约束增益（主候选）"),
    "loudness_limiter": ("control", "整体增益匹配源语音 LUFS 后，再经限幅器保证不削波"),
}
DEFAULT_CONTROLS = [
    "raw", "clamp_full", "peak_norm", "limiter",
    "loudness_match", "loudness_peak", "loudness_limiter",
]


def lookahead_limiter(wave: np.ndarray, sr: int, ceiling: float = CEILING,
                      lookahead_ms: float = LOOKAHEAD_MS,
                      release_ms: float = RELEASE_MS) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    x = np.asarray(wave, dtype=np.float64)
    peak = np.abs(x)
    needed = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12))
    look = max(1, int(sr * lookahead_ms / 1000))
    release = max(1, int(sr * release_ms / 1000))
    gain = minimum_filter1d(needed, size=2 * look + 1, mode="nearest")
    gain = uniform_filter1d(gain, size=2 * look + 1, mode="nearest")
    gain = uniform_filter1d(gain, size=release, mode="nearest")
    # The smoothed envelope can rise above the instantaneous requirement next
    # to a peak; the final per-sample minimum guarantees the ceiling.
    gain = np.minimum(gain, needed)
    return x * gain, gain


def _peak_gain_for_loudness(source_lufs: float | None, output_lufs: float | None) -> float | None:
    if source_lufs is None or output_lufs is None:
        return None
    if not (math.isfinite(source_lufs) and math.isfinite(output_lufs)):
        return None
    return float(10 ** ((source_lufs - output_lufs) / 20.0))


def apply_control(name: str, wave: np.ndarray, sr: int, source_lufs: float | None,
                  output_lufs: float | None) -> tuple[np.ndarray, dict]:
    if name not in CONTROL_DESCRIPTIONS:
        raise ValueError(f"unknown amplitude control: {name}")
    x = np.asarray(wave, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    info = {
        "control": name,
        "control_kind": CONTROL_DESCRIPTIONS[name][0],
        "control_description": CONTROL_DESCRIPTIONS[name][1],
        "input_peak": round(peak, 6),
        "loudness_gain": None,
        "gain_applied": 1.0,
        "gain_applied_db": 0.0,
        "limiter": False,
    }
    if name == "raw":
        y = x
    elif name == "clamp_full":
        y = np.clip(x, -1.0, 1.0)
    elif name == "peak_norm":
        gain = min(1.0, CEILING / peak) if peak > 0 else 1.0
        y = x * gain
        info["gain_applied"] = round(gain, 9)
        info["gain_applied_db"] = round(20 * math.log10(max(gain, 1e-12)), 6)
    elif name == "limiter":
        y, _ = lookahead_limiter(x, sr)
        info["limiter"] = True
    elif name == "loudness_match":
        gain = _peak_gain_for_loudness(source_lufs, output_lufs)
        if gain is None:
            raise RuntimeError("loudness_match requires finite source/output LUFS")
        y = x * gain
        info["loudness_gain"] = round(gain, 9)
        info["gain_applied"] = round(gain, 9)
        info["gain_applied_db"] = round(20 * math.log10(gain), 6)
    elif name == "loudness_peak":
        gain = _peak_gain_for_loudness(source_lufs, output_lufs)
        if gain is None:
            raise RuntimeError("loudness_peak requires finite source/output LUFS")
        info["loudness_gain"] = round(gain, 9)
        if peak > 0:
            gain = min(gain, CEILING / peak)
        y = x * gain
        info["gain_applied"] = round(gain, 9)
        info["gain_applied_db"] = round(20 * math.log10(max(gain, 1e-12)), 6)
    elif name == "loudness_limiter":
        gain = _peak_gain_for_loudness(source_lufs, output_lufs)
        if gain is None:
            raise RuntimeError("loudness_limiter requires finite source/output LUFS")
        y, _ = lookahead_limiter(x * gain, sr)
        info["loudness_gain"] = round(gain, 9)
        info["gain_applied"] = round(gain, 9)
        info["gain_applied_db"] = round(20 * math.log10(max(gain, 1e-12)), 6)
        info["limiter"] = True
    else:
        raise ValueError(f"unknown amplitude control: {name}")
    return y.astype(np.float32), info


def _raw_method(method: Method) -> Method:
    return Method(
        id=f"{method.id}_raw",
        label=f"{method.label} (clamp disabled)",
        kind="infer",
        description="Controlled diagnostic rerun: identical settings, vocoder clamp disabled.",
        target=method.target,
        ar_target=method.ar_target,
        convert_style=method.convert_style,
        anonymization_only=method.anonymization_only,
        stage2_zero_condition=method.stage2_zero_condition,
        vocoder_clamp=False,
        projection_mode=method.projection_mode,
        smooth_kernel=method.smooth_kernel,
        scale1=method.scale1,
        scale2=method.scale2,
        extra=dict(method.extra),
    )


def _select_study_samples(samples: list[dict], explicit: str | None,
                          per_gender: int) -> list[dict]:
    if explicit:
        wanted = [x.strip() for x in explicit.split(",") if x.strip()]
        by_id = {s["id"]: s for s in samples}
        missing = [x for x in wanted if x not in by_id]
        if missing:
            raise ValueError(f"unknown sample ids: {missing}")
        return [by_id[x] for x in wanted]
    return _select_samples(samples, None, per_gender)


def _meta_diagnostics(meta_path: Path) -> dict:
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text())
    diag = meta.get("diagnostics", {})
    cfm_calls = diag.get("cfm_calls") or []
    mel_calls = diag.get("mel_calls") or []
    last_cfm = cfm_calls[-1] if cfm_calls else {}
    cfm_mel = last_cfm.get("output_mel_stats") or {}
    source_mel = (mel_calls[0].get("mel_stats") if mel_calls else {}) or {}
    target_mel = (mel_calls[-1].get("mel_stats") if len(mel_calls) > 1 else source_mel) or {}
    return {
        "unclamped_peak": meta.get("raw_stats", {}).get("peak"),
        "unclamped_abs_gt1_ratio": meta.get("raw_stats", {}).get("abs_gt1_ratio"),
        "unclamped_abs_ge0999_ratio": meta.get("raw_stats", {}).get("abs_ge0999_ratio"),
        "unclamped_rms_dbfs": meta.get("raw_stats", {}).get("rms_dbfs"),
        "vocoder_preclamp_peak_max": diag.get("vocoder_preclamp_peak_max"),
        "vocoder_call_count": diag.get("vocoder_call_count"),
        "cfm_output_mel_peak_max": diag.get("cfm_output_mel_peak_max"),
        "cfm_output_mel_abs_mean": cfm_mel.get("abs_mean"),
        "cfm_output_mel_rms": cfm_mel.get("rms"),
        "source_mel_abs_mean": source_mel.get("abs_mean"),
        "target_mel_abs_mean": target_mel.get("abs_mean"),
        "source_mel_peak": source_mel.get("peak"),
        "target_mel_peak": target_mel.get("peak"),
        "prompt_abs_mean": last_cfm.get("prompt_abs_mean"),
        "style_abs_mean": last_cfm.get("style_abs_mean"),
        "ar_target_used": diag.get("ar_target_used"),
        "cfm_zero_condition_effective": diag.get("cfm_zero_condition_effective"),
        "inference_seconds": meta.get("inference_seconds"),
    }


def _generate_raw_runs(study_dir: Path, manifest: dict, manifest_path: Path,
                       methods: list[Method], samples: list[dict],
                       seed: int, steps: int, device: str, threads: int, workers: int,
                       timeout: int, force: bool) -> tuple[list[dict], dict]:
    raw_run_dir = study_dir / "raw_runs"
    raw_run_dir.mkdir(parents=True, exist_ok=True)
    ar_refs = manifest.get("ar_refs") or {}
    random_targets = {
        sample["id"]: _pick_random_target(manifest, sample, seed)
        for sample in samples
    }
    raw_methods = [_raw_method(m) for m in methods]
    ctx = {
        "run_dir": raw_run_dir,
        "run_id": f"{study_dir.name}_raw",
        "seed": seed,
        "steps": steps,
        "device": device,
        "device_label": device,
        "threads": threads,
        "timeout": timeout,
        "manifest": manifest,
        "ar_refs": ar_refs,
        "random_targets": random_targets,
    }
    records = []
    pending = []
    for method in raw_methods:
        for sample in samples:
            meta_path = raw_run_dir / "meta" / f"{method.id}__{sample['id']}.json"
            if not force and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                if meta.get("status") == "ok" and Path(meta.get("raw_output", "")).exists():
                    records.append({
                        "method_id": method.id, "sample_id": sample["id"],
                        "status": "ok", "reused": True,
                        "raw_path": meta["raw_output"],
                        "meta_path": str(meta_path),
                        "wall_seconds": meta.get("inference_seconds"),
                    })
                    continue
            pending.append((method, sample))

    def execute(method: Method, sample: dict) -> dict:
        record = _run_job(method, sample, ctx)
        return {
            "method_id": method.id,
            "sample_id": sample["id"],
            "status": record["status"],
            "error": record.get("error"),
            "raw_path": record.get("raw_path"),
            "meta_path": str(raw_run_dir / "meta" / f"{method.id}__{sample['id']}.json"),
            "wall_seconds": record.get("wall_seconds"),
            "peak_rss_mb": record.get("peak_rss_mb"),
        }

    from concurrent.futures import ThreadPoolExecutor, as_completed

    if pending:
        print(f"raw runs: {len(pending)} pending, {len(records)} reused; workers={workers}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(execute, m, s) for m, s in pending]
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                records.append(record)
                print(f"raw [{index}/{len(pending)}] {record['status']} "
                      f"{record['method_id']} / {record['sample_id']} "
                      f"wall={record.get('wall_seconds')}s")
    info = {
        "raw_run_dir": str(raw_run_dir),
        "raw_run_id": ctx["run_id"],
        "raw_methods": [m.id for m in raw_methods],
        "random_targets": {
            sid: ({"id": t["id"], "path": t["path"]} if t else None)
            for sid, t in random_targets.items()
        },
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file_prepare(manifest_path),
        "seed": seed,
        "steps": steps,
        "device": device,
        "threads": threads,
        "workers": workers,
    }
    return records, info


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    cleaned = [float(v) for v in values if v is not None]
    if not cleaned:
        return None, None
    mean = float(np.mean(cleaned))
    std = float(np.std(cleaned, ddof=1)) if len(cleaned) > 1 else 0.0
    return round(mean, 6), round(std, 6)


def _official_summary(official_rows: list[dict], methods: list[Method]) -> list[dict]:
    summary = []
    for method in methods:
        rows = [r for r in official_rows if r["method_id"] == method.id]
        errors = sum((r.get("substitutions") or 0) + (r.get("deletions") or 0)
                     + (r.get("insertions") or 0) for r in rows)
        words = sum(r.get("ref_words") or 0 for r in rows)
        entry = {
            "method_id": method.id,
            "method_label": method.label,
            "control": "official",
            "control_kind": "official",
            "n": len(rows),
            "corpus_wer": round(errors / words, 6) if words else None,
        }
        for key in ("wer", "cam_similarity", "ecapa_similarity",
                    "clipped_ratio", "output_lufs", "duration_ratio"):
            mean, std = _mean_std([r.get(key) for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
        entry["control_abs_gt1_ratio_mean"] = None
        entry["control_abs_gt1_ratio_std"] = None
        entry["gain_applied_db_mean"] = 0.0
        entry["gain_applied_db_std"] = 0.0
        summary.append(entry)
    return summary


def _aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in records:
        groups.setdefault((row["method_id"], row["control"]), []).append(row)
    summary = []
    keys = [
        "control_peak", "control_abs_gt1_ratio", "control_abs_ge0999_ratio",
        "clipped_ratio", "wer", "cam_similarity", "ecapa_similarity",
        "output_lufs", "duration_ratio", "gain_applied_db",
    ]
    for (method_id, control), rows in groups.items():
        entry = {
            "method_id": method_id,
            "method_label": rows[0]["method_label"],
            "control": control,
            "control_kind": rows[0]["control_kind"],
            "n": len(rows),
        }
        errors = sum((r.get("substitutions") or 0) + (r.get("deletions") or 0)
                     + (r.get("insertions") or 0) for r in rows)
        words = sum(r.get("ref_words") or 0 for r in rows)
        entry["corpus_wer"] = round(errors / words, 6) if words else None
        for key in keys:
            values = [r.get(key) for r in rows if r.get(key) is not None]
            if not values:
                entry[f"{key}_mean"] = None
                entry[f"{key}_std"] = None
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            entry[f"{key}_mean"] = round(mean, 6)
            entry[f"{key}_std"] = round(std, 6)
        if control in ("raw", "clamp_full"):
            cc = [r.get("control_pre_export_abs_gt1_ratio") for r in rows
                  if r.get("control_pre_export_abs_gt1_ratio") is not None]
            entry["pre_export_gt1_mean"] = round(float(np.mean(cc)), 6) if cc else None
        summary.append(entry)
    return summary


def _official_rows(official: list[dict], methods: list[Method],
                   samples: list[dict]) -> list[dict]:
    by_key = {(r["method_id"], r["sample_id"]): r for r in official}
    rows = []
    for method in methods:
        for sample in samples:
            row = by_key.get((method.id, sample["id"]))
            if row is None or row.get("metric_status") != "ok":
                raise RuntimeError(
                    f"official metrics missing for {method.id}/{sample['id']}; "
                    "run the formal batch (with metrics) first"
                )
            rows.append(row)
    return rows


def _flatten_official(row: dict) -> dict:
    return {
        "official_output_path": row.get("output_path"),
        "official_cam_similarity": row.get("cam_similarity"),
        "official_ecapa_similarity": row.get("ecapa_similarity"),
        "official_wer": row.get("wer"),
        "official_ref_words": row.get("ref_words"),
        "official_substitutions": row.get("substitutions"),
        "official_deletions": row.get("deletions"),
        "official_insertions": row.get("insertions"),
        "official_clipped_ratio": row.get("clipped_ratio"),
        "official_clipped_gt1_ratio": row.get("clipped_gt1_ratio"),
        "official_output_lufs": row.get("output_lufs"),
        "official_raw_peak": row.get("raw_peak"),
        "official_duration_ratio": row.get("duration_ratio"),
        "official_vocoder_preclamp_peak_max": row.get("vocoder_preclamp_peak_max"),
    }


def _evaluate(records: list[dict], official_by_key: dict, methods_by_id: dict,
              study_dir: Path, skip_metrics: bool) -> None:
    computer = None if skip_metrics else MetricComputer()
    for index, record in enumerate(records, 1):
        official = official_by_key[(record["method_id"], record["sample_id"])]
        record.update(_flatten_official(official))
        if skip_metrics:
            record["metric_status"] = "skipped"
            continue
        try:
            metric = computer.evaluate(
                Path(official["source_path"]), Path(record["wav_path"]),
                official["transcript"], raw_path=Path(record["control_raw_path"]),
            )
            record.update(metric)
            record["metric_status"] = "ok"
        except Exception as exc:  # keep going; report per-row errors
            record["metric_status"] = "error"
            record["metric_error"] = f"{type(exc).__name__}: {exc}"
        print(f"metrics [{index}/{len(records)}] {record['method_id']} / "
              f"{record['sample_id']} / {record['control']}: {record['metric_status']}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _f(entry: dict, key: str, digits: int = 3) -> str:
    mean = entry.get(f"{key}_mean")
    std = entry.get(f"{key}_std")
    if mean is None:
        return "n/a"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _plot_study(summary: list[dict], records: list[dict], study_dir: Path,
                methods: list[Method], representative: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = study_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures = []

    control_order = [c for c in DEFAULT_CONTROLS if any(
        r["control"] == c for r in records)]
    colors = {
        "official": "#111827", "raw": "#9ca3af", "clamp_full": "#6b7280",
        "peak_norm": "#2563eb", "limiter": "#16a34a",
        "loudness_match": "#f59e0b", "loudness_peak": "#dc2626",
        "loudness_limiter": "#7c3aed",
    }
    metrics = [
        ("control_abs_gt1_ratio", "Float |x| > 1.0 (%)", 100.0),
        ("clipped_ratio", "PCM16 |x| >= 0.999 (%)", 100.0),
        ("wer", "WER", 1.0),
        ("cam_similarity", "CAM++ similarity", 1.0),
        ("ecapa_similarity", "ECAPA similarity", 1.0),
        ("output_lufs", "Output LUFS", 1.0),
        ("gain_applied_db", "Applied gain (dB)", 1.0),
    ]
    for method in methods:
        entries = [e for e in summary if e["method_id"] == method.id]
        ordered = [e for e in entries if e["control"] == "official"]
        ordered += [e for c in control_order for e in entries if e["control"] == c]
        labels = [e["control"] for e in ordered]
        fig, axes = plt.subplots(len(metrics), 1, figsize=(8.2, 2.1 * len(metrics) + 0.6),
                                 sharex=True)
        for ax, (key, title, scale) in zip(axes, metrics):
            values = []
            for entry in ordered:
                value = entry.get(f"{key}_mean")
                values.append(0.0 if value is None else value * scale)
            ax.bar(range(len(ordered)), values,
                   color=[colors.get(label, "#64748b") for label in labels], alpha=0.88)
            ax.set_ylabel(title, fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(labelsize=7)
        axes[-1].set_xticks(range(len(labels)))
        axes[-1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        fig.suptitle(f"Amplitude-control comparison · {method.label}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        out = fig_dir / f"control_metrics_{method.id}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        figures.append(out)

    # Before/after waveform comparison for the worst official-clipping sample.
    if representative:
        method_id = representative["method_id"]
        sample_id = representative["sample_id"]
        key_rows = {(r["control"]): r for r in records
                    if r["method_id"] == method_id and r["sample_id"] == sample_id}
        official_path = representative.get("official_output_path") or representative["output_path"]
        official_wave, sr = sf.read(official_path, always_2d=False)
        official_wave = np.asarray(official_wave, dtype=np.float64)
        variants = ["raw", "peak_norm", "loudness_peak", "limiter"]
        present = [name for name in variants if name in key_rows]
        if present:
            raw_wave = np.asarray(np.load(key_rows["raw"]["control_raw_path"]), dtype=np.float64)
            peak_index = int(np.argmax(np.abs(raw_wave)))
            half = int(0.05 * sr)
            zoom = slice(max(0, peak_index - half), min(len(raw_wave), peak_index + half))
            rows = [("official", official_wave, colors["official"])]
            rows += [(name, np.asarray(np.load(key_rows[name]["control_raw_path"]),
                                       dtype=np.float64), colors[name])
                     for name in present]
            peak_limit = max(1.05, float(np.max(np.abs(raw_wave))) * 1.06)
            fig, axes = plt.subplots(len(rows), 2, figsize=(12, 1.9 * len(rows) + 0.6),
                                     gridspec_kw={"width_ratios": [2.4, 1]})
            for row_index, (name, wave, color) in enumerate(rows):
                full_ax, zoom_ax = axes[row_index]
                step = max(1, len(wave) // 3000)
                blocks = wave[:(len(wave) // step) * step].reshape(-1, step)
                centers = (np.arange(blocks.shape[0]) + 0.5) * step / sr
                full_ax.fill_between(centers, blocks.min(axis=1), blocks.max(axis=1),
                                     color=color, linewidth=0)
                for level in (-1.0, 1.0):
                    full_ax.axhline(level, color="#6b7280", linestyle=":", linewidth=0.7)
                full_ax.set_xlim(0, len(wave) / sr)
                full_ax.set_ylim(-peak_limit, peak_limit)
                full_ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7)
                full_ax.tick_params(labelsize=7)
                full_ax.grid(alpha=0.15)
                zoom_ax.plot(wave[zoom], color=color, linewidth=0.7)
                for level in (-1.0, 1.0):
                    zoom_ax.axhline(level, color="#6b7280", linestyle=":", linewidth=0.7)
                zoom_ax.set_ylim(-peak_limit, peak_limit)
                zoom_ax.tick_params(labelsize=7)
                zoom_ax.grid(alpha=0.15)
                if row_index == 0:
                    full_ax.set_title("full waveform (min/max envelope, dotted = ±1)", fontsize=8)
                    zoom_ax.set_title("zoom around unclamped peak", fontsize=8)
            fig.suptitle(f"Waveform before/after amplitude control · {method_id} / {sample_id}",
                         fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            out = fig_dir / f"waveform_compare_{method_id}_{sample_id}.png"
            fig.savefig(out, dpi=140)
            plt.close(fig)
            figures.append(out)

    # Diagnosis scatter: is the unclamped peak explained by CFM mel level?
    pairs = [(r["cfm_output_mel_abs_mean"], r["vocoder_preclamp_peak_max"])
             for r in records if r["control"] == "raw"
             and r.get("cfm_output_mel_abs_mean") is not None
             and r.get("vocoder_preclamp_peak_max") is not None]
    if len(pairs) >= 3:
        xs = np.array([p[0] for p in pairs])
        ys = np.array([p[1] for p in pairs])
        corr = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 0 and ys.std() > 0 else None
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        ax.scatter(xs, ys, color="#dc2626")
        ax.set_xlabel("CFM output mel |x| mean")
        ax.set_ylabel("vocoder pre-clamp peak")
        ax.set_title(f"Mel level vs vocoder peak (r={corr:.3f})" if corr is not None
                     else "Mel level vs vocoder peak")
        ax.grid(alpha=0.25)
        out = fig_dir / "diagnosis_mel_vs_peak.png"
        fig.tight_layout()
        fig.savefig(out, dpi=130)
        plt.close(fig)
        figures.append(out)
        return figures
    return figures


def _write_markdown(path: Path, study_meta: dict, records: list[dict], summary: list[dict],
                    diagnosis: list[dict], figures: list[Path], study_dir: Path) -> None:
    lines = []
    lines.append(f"# A095 削波受控诊断与自适应幅值控制 · {study_meta['study_id']}")
    lines.append("")
    lines.append("## 目的与设计")
    lines.append("")
    lines.append("- 控制变量：只关闭 BigVGAN 末端 `clamp(-1, 1)`，其余参数（方法、AR 目标、"
                 "扩散步数、种子、prompt/style）与正式运行完全一致，重新生成未经截断的 float 波形。")
    lines.append("- 官方 clamp 输出不被覆盖；所有改进均是在原始 float 波形后处理，单独标注为自主改进。")
    lines.append(f"- 样本子集：{study_meta['n_samples']} 条（{study_meta['samples']}），"
                 f"方法：{study_meta['methods']}。子集按清单顺序固定，不依据实验结果挑选。")
    lines.append(f"- 原始 float 运行目录：`{study_meta['raw_runs']['raw_run_dir']}`")
    lines.append("")
    lines.append("## 削波定位")
    lines.append("")
    lines.append("| 方法 | 样本 | 官方 raw peak | 未截断 peak | 未截断 \\|x\\|>1 % | vocoder pre-clamp peak | "
                 "CFM mel \\|x\\|均值 | 目标 mel \\|x\\|均值 | AR 外部目标 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in diagnosis:
        lines.append(
            f"| {row['method_id']} | {row['sample_id']} | {_num(row.get('official_raw_peak'))} | "
            f"{_num(row.get('unclamped_peak'))} | {_pct(row.get('unclamped_abs_gt1_ratio'))} | "
            f"{_num(row.get('vocoder_preclamp_peak_max'))} | "
            f"{_num(row.get('cfm_output_mel_abs_mean'))} | {_num(row.get('target_mel_abs_mean'))} | "
            f"{row.get('ar_target_used')} |"
        )
    lines.append("")
    lines.append("说明：官方输出 raw peak 在 clamp 生效时为 1.0；如果未截断 float 的 peak 已 > 1，"
                 "则削波发生在声码器内部，而不是 PCM16 导出。vocoder pre-clamp peak 是同一运行中"
                 "`conv_post` 输出（clamp 之前）的峰值，可与最终波形互相验证。")
    lines.append("")
    corr = study_meta.get("mel_peak_correlation")
    lines.append(f"- CFM 输出 mel 电平与 vocoder pre-clamp peak 的 Pearson r = "
                 f"{'n/a' if corr is None else f'{corr:.3f}'}；该相关只描述本子集，不作因果推断。")
    lines.append("- 基线审计（built-in Seed-VC）也出现 raw peak > 1，说明超范围是 BigVGAN 末端"
                 "clamp 与固定输出增益的共同结果，并非 Projected CFG 特有。")
    lines.append("")
    lines.append("## 幅值控制对比（样本均值±标准差）")
    lines.append("")
    lines.append("| 方法 | 控制 | 类型 | n | 控制后 \\|x\\|>1 % | PCM16 ≥0.999 % | WER↓ | 语料 WER↓ | "
                 "CAM++↓ | ECAPA↓ | LUFS | 增益 dB |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for method_id in dict.fromkeys(r["method_id"] for r in summary):
        entries = [e for e in summary if e["method_id"] == method_id]
        for entry in entries:
            lines.append(
                f"| {entry['method_label']} | {entry['control']} | {entry['control_kind']} | "
                f"{entry['n']} | {_pct(entry.get('control_abs_gt1_ratio_mean'))} | "
                f"{_pct(entry.get('clipped_ratio_mean'))} | {_f(entry, 'wer')} | "
                f"{_num(entry.get('corpus_wer'))} | {_f(entry, 'cam_similarity')} | "
                f"{_f(entry, 'ecapa_similarity')} | {_f(entry, 'output_lufs', 1)} | "
                f"{_f(entry, 'gain_applied_db', 2)} |"
            )
    lines.append("")
    lines.append("控制定义：")
    lines.append("")
    for name, (kind, description) in CONTROL_DESCRIPTIONS.items():
        if any(r["control"] == name for r in records):
            lines.append(f"- `{name}`（{kind}）：{description}。")
    lines.append("")
    lines.append("## 结论与限制")
    lines.append("")
    lines.append("- 是否改进以真实指标为准：削波率降低不等于 WER/相似度不变差；"
                 "如果某个控制在可懂度或说话人相似度上退化，报告中如实保留。")
    lines.append("- `loudness_match` 只匹配源语言响度、不保护峰值，可能出现新的削波，作为反例保留。")
    lines.append("- 本子集样本量有限；结论只针对本子集与该 CPU/权重组合，不外推到全部 30 条或 GPU 环境。")
    lines.append("- 削波率指标：`|x|>1` 是浮点波形超出满刻度的比例；`PCM16 ≥0.999` 是导出后"
                 "接近满刻度的比例（含 clamp/导出截断）。")
    lines.append("")
    lines.append("## 图表")
    lines.append("")
    for figure in figures:
        lines.append(f"![{figure.stem}]({figure.relative_to(study_dir)})")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}"


def run_clip_study(run_dir: Path, data_dir: Path = DATA_DIR, out_dir: Path | None = None,
                   method_ids: str = "global,smooth21", per_gender: int = 3,
                   samples: str | None = None, controls: str | None = None,
                   device: str = "cpu", threads: int = 2, workers: int = 2,
                   timeout: int = 2400, force: bool = False,
                   skip_metrics: bool = False) -> Path:
    run_dir = Path(run_dir).resolve()
    run_meta = json.loads((run_dir / "run.json").read_text())
    metrics_rows = json.loads((run_dir / "metrics.json").read_text())
    metrics_rows = [r for r in metrics_rows if r.get("metric_status") == "ok"]
    if not metrics_rows:
        raise RuntimeError(f"no successful metric rows under {run_dir}")

    methods_config_path = Path(run_meta["methods_config"])
    _, all_methods = load_methods(methods_config_path)
    wanted = [x.strip() for x in method_ids.split(",") if x.strip()]
    methods_by_id = {m.id: m for m in all_methods}
    missing = [x for x in wanted if x not in methods_by_id]
    if missing:
        raise ValueError(f"unknown methods: {missing}")
    methods = [methods_by_id[x] for x in wanted]

    data_dir = Path(data_dir).resolve()
    if data_dir == DATA_DIR.resolve() and run_meta.get("manifest"):
        # Default to the manifest the official run actually used (formal30).
        data_dir = Path(run_meta["manifest"]).resolve().parent
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    selected = _select_study_samples(manifest["samples"], samples, per_gender)
    selected = [s for s in selected if s["id"] in run_meta["samples"]]
    if not selected:
        raise RuntimeError("no study samples intersect the official run's sample list")

    official = _official_rows(metrics_rows, methods, selected)
    official_by_key = {(r["method_id"], r["sample_id"]): r for r in official}
    seed = int(run_meta["seed"])
    # _run_job reads steps from ctx; keep exactly the formal value.
    study_dir = (Path(out_dir) if out_dir else run_dir / "clip_study").resolve()
    study_dir.mkdir(parents=True, exist_ok=True)
    study_id = study_dir.name
    control_names = ([c.strip() for c in controls.split(",") if c.strip()]
                     if controls else list(DEFAULT_CONTROLS))
    unknown = [c for c in control_names if c not in CONTROL_DESCRIPTIONS]
    if unknown:
        raise ValueError(f"unknown controls: {unknown}")

    started = time.time()
    raw_records, raw_info = _generate_raw_runs(
        study_dir, manifest, manifest_path, methods, selected,
        seed, int(run_meta["steps"]), device, threads, workers, timeout, force,
    )
    errors = [r for r in raw_records if r["status"] != "ok"]
    if errors:
        raise RuntimeError(f"raw runs failed: {errors}")

    records = []
    for method in methods:
        for sample in selected:
            official_row = official_by_key[(method.id, sample["id"])]
            raw_record = next(
                r for r in raw_records
                if r["method_id"] == f"{method.id}_raw" and r["sample_id"] == sample["id"]
            )
            raw_meta_path = Path(raw_record["meta_path"])
            raw_meta = json.loads(raw_meta_path.read_text())
            raw_sr = int(raw_meta.get("sample_rate")
                         or official_row.get("output_sample_rate") or 22050)
            diagnosis = _meta_diagnostics(raw_meta_path)
            raw_wave = np.asarray(np.load(raw_record["raw_path"]), dtype=np.float32)
            output_lufs = integrated_lufs(raw_wave, raw_sr)
            source_lufs = official_row.get("source_lufs")
            for control in control_names:
                controlled, info = apply_control(control, raw_wave, raw_sr,
                                                 source_lufs, output_lufs)
                variant_dir = study_dir / "variants" / method.id / control
                variant_dir.mkdir(parents=True, exist_ok=True)
                float_path = variant_dir / f"{sample['id']}.float.wav"
                pcm_path = variant_dir / f"{sample['id']}.wav"
                npy_path = variant_dir / f"{sample['id']}.float.npy"
                sf.write(float_path, controlled, raw_sr, subtype="FLOAT")
                sf.write(pcm_path, controlled, raw_sr, subtype="PCM_16")
                np.save(npy_path, controlled)
                pre_export = float_stats(controlled)
                record = {
                    "study_id": study_id,
                    "method_id": method.id,
                    "method_label": method.label,
                    "sample_id": sample["id"],
                    "speaker_id": sample.get("speaker_id"),
                    "gender": sample.get("gender"),
                    "transcript": sample.get("transcript"),
                    "sample_rate": raw_sr,
                    "control": control,
                    "control_kind": info["control_kind"],
                    "control_description": info["control_description"],
                    "control_peak": pre_export["peak"],
                    "control_pre_export_abs_gt1_ratio": pre_export["abs_gt1_ratio"],
                    "control_pre_export_abs_ge0999_ratio": pre_export["abs_ge0999_ratio"],
                    "control_abs_gt1_ratio": pre_export["abs_gt1_ratio"],
                    "control_abs_ge0999_ratio": pre_export["abs_ge0999_ratio"],
                    "gain_applied": info["gain_applied"],
                    "gain_applied_db": info["gain_applied_db"],
                    "loudness_gain": info["loudness_gain"],
                    "limiter": info["limiter"],
                    "input_peak": info["input_peak"],
                    "float_path": str(float_path),
                    "wav_path": str(pcm_path),
                    "control_raw_path": str(npy_path),
                    "source_path": official_row.get("source_path"),
                    "source_lufs": source_lufs,
                    "raw_input_lufs": output_lufs,
                    **diagnosis,
                }
                records.append(record)

    official_by_key = {(r["method_id"], r["sample_id"]): r for r in official}
    methods_by_id = {m.id: m for m in methods}
    _evaluate(records, official_by_key, methods_by_id, study_dir, skip_metrics)

    diagnosis_rows = []
    for method in methods:
        for sample in selected:
            raw_record = next(r for r in raw_records
                              if r["method_id"] == f"{method.id}_raw"
                              and r["sample_id"] == sample["id"])
            diag = _meta_diagnostics(Path(raw_record["meta_path"]))
            official_row = official_by_key[(method.id, sample["id"])]
            diagnosis_rows.append({
                "method_id": method.id,
                "sample_id": sample["id"],
                "official_raw_peak": official_row.get("raw_peak"),
                **diag,
            })

    pairs = [(d.get("cfm_output_mel_abs_mean"), d.get("vocoder_preclamp_peak_max"))
             for d in diagnosis_rows
             if d.get("cfm_output_mel_abs_mean") is not None
             and d.get("vocoder_preclamp_peak_max") is not None]
    corr = None
    if len(pairs) >= 3:
        xs = np.array([p[0] for p in pairs])
        ys = np.array([p[1] for p in pairs])
        if xs.std() > 0 and ys.std() > 0:
            corr = round(float(np.corrcoef(xs, ys)[0, 1]), 6)

    summary = _official_summary(official, methods) + _aggregate(records)
    representative = None
    official_pairs = [(r.get("clipped_ratio") or 0.0, r) for r in official]
    if official_pairs:
        _, worst = max(official_pairs, key=lambda item: item[0])
        representative = worst

    study_meta = {
        "schema": "a095.clip_study.v1",
        "study_id": study_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_run": str(run_dir),
        "source_run_id": run_meta["run_id"],
        "seed": seed,
        "steps": run_meta["steps"],
        "n_samples": len(selected),
        "samples": [s["id"] for s in selected],
        "methods": [m.id for m in methods],
        "controls": control_names,
        "device": device,
        "threads": threads,
        "workers": workers,
        "elapsed_sec": round(time.time() - started, 1),
        "mel_peak_correlation": corr,
        "ceiling": CEILING,
        "limiter_lookahead_ms": LOOKAHEAD_MS,
        "limiter_release_ms": RELEASE_MS,
        "raw_runs": raw_info,
        "official_metrics_sha256": sha256_file(run_dir / "metrics.json"),
        "note": "Adaptive amplitude control is an independent engineering improvement, not part of the paper method.",
    }
    _write_csv(study_dir / "clip_study.csv", records)
    _write_csv(study_dir / "clip_diagnosis.csv", diagnosis_rows)
    (study_dir / "clip_study.json").write_text(
        json.dumps({"meta": study_meta, "summary": summary, "records": records},
                   ensure_ascii=False, indent=2))
    figures = _plot_study(summary, records, study_dir, methods, representative)
    _write_markdown(study_dir / "clip_study.md", study_meta, records, summary,
                    diagnosis_rows, figures, study_dir)
    return study_dir
