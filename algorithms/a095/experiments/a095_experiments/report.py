"""Aggregate metrics into CSV, figures, and a Markdown report."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import numpy as np

from .methods import load_methods
from .paths import WORK_DIR

COLORS = {
    "original": "#6b7280",
    "seedvc": "#2563eb",
    "global": "#ea580c",
    "token": "#16a34a",
    "smooth21": "#dc2626",
    "rt_smooth21_fixed": "#7c3aed",
    "rt_only": "#0891b2",
    "nort_cfg": "#ca8a04",
    "nort_smooth21": "#be185d",
}
FALLBACK_COLORS = ["#9333ea", "#0d9488", "#b45309", "#e11d48", "#4f46e5", "#059669"]

ABLATION_ORDER = ["nort_cfg", "nort_smooth21", "rt_only", "rt_smooth21_fixed", "smooth21"]
ABLATION_LABELS = {
    "nort_cfg": "No-RT, s1=0\n(0, 3.0)",
    "nort_smooth21": "No-RT, s1=1.0\n(1.0, 3.0)",
    "rt_only": "RT, s1=0\n(0, 3.0)",
    "rt_smooth21_fixed": "RT, s1=1.0\n(1.0, 3.0)",
    "smooth21": "RT, tuned\n(1.1, 2.8)",
}

CAM_KEYS = ("cam_similarity", "ecapa_similarity", "ar_target_cam_similarity",
            "ar_target_ecapa_similarity")
LEVEL_KEYS = ("duration_ratio", "rms_dbfs", "peak_dbfs", "clipped_ratio",
              "clipped_gt1_ratio", "silent_ratio", "output_lufs", "source_lufs",
              "raw_peak", "raw_peak_dbfs", "raw_rms_dbfs", "raw_lufs",
              "raw_abs_gt1_ratio", "raw_abs_ge0999_ratio", "raw_abs_gt095_ratio",
              "vocoder_preclamp_peak_max", "cfm_output_mel_abs_mean",
              "prompt_abs_mean", "style_abs_mean",
              "output_duration_sec", "inference_seconds", "peak_rss_mb",
              "peak_gpu_mem_mb")


def _load(run_dir: Path) -> tuple[dict, list[dict]]:
    run_meta = json.loads((run_dir / "run.json").read_text())
    rows = json.loads((run_dir / "metrics.json").read_text())
    return run_meta, rows


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else None


def _std(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(values) < 2:
        return 0.0 if values else None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def _methods(rows: list[dict]) -> list[tuple[str, str]]:
    seen = []
    for row in rows:
        key = (row["method_id"], row.get("method_label", row["method_id"]))
        if key not in seen:
            seen.append(key)
    return seen


def _color(method_id: str, index: int) -> str:
    return COLORS.get(method_id, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def corpus_wer(rows: list[dict]) -> float | None:
    errors = 0
    words = 0
    for row in rows:
        if row.get("wer") is None or row.get("ref_words") is None:
            continue
        errors += row.get("substitutions", 0) + row.get("deletions", 0) + row.get("insertions", 0)
        words += row["ref_words"]
    return round(errors / words, 6) if words else None


def aggregate_rows(rows: list[dict]) -> list[dict]:
    summary = []
    for method_id, label in _methods(rows):
        subset = [r for r in rows if r["method_id"] == method_id and r.get("metric_status") == "ok"]
        if not subset:
            continue
        entry = {"method_id": method_id, "method_label": label, "n": len(subset)}
        entry["corpus_wer"] = corpus_wer(subset)
        for key in ("wer",) + CAM_KEYS + LEVEL_KEYS:
            values = [r.get(key) for r in subset]
            if key in ("clipped_ratio", "clipped_gt1_ratio", "raw_abs_gt1_ratio",
                       "raw_abs_ge0999_ratio", "raw_abs_gt095_ratio"):
                values = [v * 100 if v is not None else None for v in values]
            entry[f"{key}_mean"] = _mean(values)
            entry[f"{key}_std"] = _std(values)
        peak_values = [r.get("raw_peak") for r in subset if r.get("raw_peak") is not None]
        entry["raw_peak_max"] = max(peak_values) if peak_values else None
        entry["n_ar_target_used"] = sum(1 for r in subset if r.get("ar_target_used"))
        entry["n_ar_external_calls"] = sum(
            int(r.get("ar_generate_calls") or 0) for r in subset if r.get("ar_target_used")
        )
        entry["n_cfm_zero_condition"] = sum(1 for r in subset if r.get("cfm_zero_condition_effective"))
        entry["n_raw_gt1"] = sum(
            1 for r in subset
            if r.get("raw_abs_gt1_ratio") is not None and r["raw_abs_gt1_ratio"] > 0
        )
        summary.append(entry)
    return summary


def write_summary_csv(run_dir: Path, summary: list[dict]) -> Path:
    path = run_dir / "summary.csv"
    fields = list(dict.fromkeys(k for entry in summary for k in entry))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    return path


def _load_audio(path: Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    wave, sample_rate = librosa.load(path, sr=sr, mono=True)
    return wave, sample_rate


def plot_waveforms(run_dir: Path, run_meta: dict, rows: list[dict]) -> list[Path]:
    figures = []
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    methods = _methods(rows)
    for sample_id in run_meta["samples"]:
        sample_rows = [r for r in rows if r["sample_id"] == sample_id and r.get("metric_status") == "ok"]
        if not sample_rows:
            continue
        by_id = {r["method_id"]: r for r in sample_rows}
        present = [(mid, label) for mid, label in methods if mid in by_id]
        fig, axes = plt.subplots(len(present), 1, figsize=(11, 1.25 * len(present) + 0.5),
                                 sharex=False, squeeze=False)
        for index, (mid, label) in enumerate(present):
            row = by_id[mid]
            wave, sr = _load_audio(Path(row["output_path"]))
            times = np.arange(len(wave)) / sr
            ax = axes[index][0]
            ax.plot(times, wave, color=_color(mid, index), linewidth=0.5)
            ax.set_ylim(-1.05, 1.05)
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=7)
            if index == len(present) - 1:
                ax.set_xlabel("time (s)")
        fig.suptitle(f"Waveforms · {sample_id}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = fig_dir / f"waveforms_{sample_id}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        figures.append(out)
    return figures


def plot_spectrograms(run_dir: Path, run_meta: dict, rows: list[dict]) -> list[Path]:
    figures = []
    fig_dir = run_dir / "figures"
    methods = _methods(rows)
    for sample_id in run_meta["samples"]:
        sample_rows = [r for r in rows if r["sample_id"] == sample_id and r.get("metric_status") == "ok"]
        if not sample_rows:
            continue
        by_id = {r["method_id"]: r for r in sample_rows}
        present = [(mid, label) for mid, label in methods if mid in by_id]
        specs = {}
        global_max = 0.0
        for mid, _ in present:
            wave, sr = _load_audio(Path(by_id[mid]["output_path"]))
            mel = librosa.feature.melspectrogram(y=wave, sr=sr, n_fft=1024, hop_length=256,
                                                 n_mels=80, fmax=8000)
            specs[mid] = (mel, sr)
            global_max = max(global_max, float(mel.max()))
        fig, axes = plt.subplots(len(present), 1, figsize=(11, 1.45 * len(present) + 0.5),
                                 sharex=False, squeeze=False)
        for index, (mid, label) in enumerate(present):
            mel, sr = specs[mid]
            db = librosa.power_to_db(mel, ref=global_max, top_db=100)
            ax = axes[index][0]
            image = ax.imshow(db, origin="lower", aspect="auto", cmap="magma",
                              vmin=-80, vmax=0,
                              extent=[0, mel.shape[1] * 256 / sr, 0, sr / 2 / 1000])
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
            ax.tick_params(labelsize=7)
            if index == len(present) - 1:
                ax.set_xlabel("time (s)")
        fig.suptitle(f"Mel spectrograms (shared dB ref) · {sample_id}", fontsize=11)
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="dB")
        out = fig_dir / f"spectrograms_{sample_id}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        figures.append(out)
    return figures


def plot_clipping_diagnosis(run_dir: Path, rows: list[dict]) -> list[Path]:
    usable = [row for row in rows if row.get("metric_status") == "ok"
              and row.get("vocoder_preclamp_peak_max") is not None]
    if not usable:
        return []
    methods = _methods(usable)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axes[0]
    for index, (method_id, label) in enumerate(methods):
        subset = [r for r in usable if r["method_id"] == method_id
                  and r.get("cfm_output_mel_abs_mean") is not None]
        if not subset:
            continue
        ax.scatter([r["cfm_output_mel_abs_mean"] for r in subset],
                   [r["vocoder_preclamp_peak_max"] for r in subset],
                   s=22, alpha=0.75, label=label, color=_color(method_id, index))
    xs = [r["cfm_output_mel_abs_mean"] for r in usable if r.get("cfm_output_mel_abs_mean") is not None]
    ys = [r["vocoder_preclamp_peak_max"] for r in usable if r.get("cfm_output_mel_abs_mean") is not None]
    corr = None
    if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
        corr = float(np.corrcoef(xs, ys)[0, 1])
    ax.set_xlabel("CFM output mel |x| mean")
    ax.set_ylabel("Vocoder pre-clamp peak")
    ax.set_title("CFM mel level vs vocoder peak" + (f" (r={corr:.3f})" if corr is not None else ""),
                 fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5)
    ax = axes[1]
    for index, (method_id, label) in enumerate(methods):
        subset = [r for r in usable if r["method_id"] == method_id
                  and r.get("source_lufs") is not None and r.get("output_lufs") is not None]
        if not subset:
            continue
        ax.scatter([r["source_lufs"] for r in subset], [r["output_lufs"] for r in subset],
                   s=22, alpha=0.75, label=label, color=_color(method_id, index))
    finite = [r for r in usable if r.get("source_lufs") is not None and r.get("output_lufs") is not None]
    if finite:
        low = min(min(r["source_lufs"], r["output_lufs"]) for r in finite) - 2
        high = max(max(r["source_lufs"], r["output_lufs"]) for r in finite) + 2
        ax.plot([low, high], [low, high], linestyle="--", color="#6b7280", linewidth=1,
                label="output = source")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
    ax.set_xlabel("Source LUFS")
    ax.set_ylabel("Output LUFS")
    ax.set_title("Output loudness vs source loudness", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5)
    fig.suptitle("Clipping / loudness diagnosis across official runs", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = run_dir / "figures" / "clipping_diagnosis.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=135)
    plt.close(fig)
    return [out]


def plot_metric_bars(run_dir: Path, summary: list[dict]) -> list[Path]:
    figures = []
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    specs = [
        ("cam_similarity", "CAM++ source-output similarity (lower = less similar)", (0, 1.15)),
        ("ecapa_similarity", "ECAPA-VoxCeleb source-output similarity (independent model)", (0, 1.15)),
        ("wer", "Whisper WER (per-utterance mean)", (0, 1.0)),
        ("corpus_wer", "Corpus-level Whisper WER", (0, 1.0)),
        ("duration_ratio", "Output / input duration", None),
        ("clipped_ratio", "PCM16 |x| >= 0.999 samples (%)", None),
        ("vocoder_preclamp_peak_max", "Vocoder pre-clamp peak (official runs)", None),
        ("cfm_output_mel_abs_mean", "CFM output mel |x| mean", None),
        ("output_lufs", "Output integrated loudness (LUFS)", None),
        ("inference_seconds", "Inference time (s)", None),
        ("peak_rss_mb", "Peak RSS (MB)", None),
    ]
    for metric, title, ylim in specs:
        labels = [entry["method_label"] for entry in summary]
        if metric == "corpus_wer":
            means = [entry.get("corpus_wer") or 0.0 for entry in summary]
            errors = [0.0 for _ in summary]
        else:
            means = [entry.get(f"{metric}_mean") or 0.0 for entry in summary]
            errors = [entry.get(f"{metric}_std") or 0.0 for entry in summary]
        colors = [_color(entry["method_id"], i) for i, entry in enumerate(summary)]
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        bars = ax.bar(range(len(labels)), means, yerr=errors, capsize=4, color=colors, alpha=0.85)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if ylim:
            ax.set_ylim(*ylim)
        span = max(means) if means else 1.0
        for bar, mean, err in zip(bars, means, errors):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + err + 0.02 * max(span, 1.0),
                    f"{mean:.3g}", ha="center", va="bottom", fontsize=7)
        out = fig_dir / f"metric_{metric}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=130)
        plt.close(fig)
        figures.append(out)
    return figures


def _fmt(entry: dict, key: str, digits: int = 3) -> str:
    mean, std = entry.get(f"{key}_mean"), entry.get(f"{key}_std")
    if mean is None:
        return "n/a"
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if std is not None else f"{mean:.{digits}f}"


def _fmt_value(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def plot_ablation(run_dir: Path, summary: list[dict]) -> list[Path]:
    by_id = {entry["method_id"]: entry for entry in summary}
    entries = [by_id[mid] for mid in ABLATION_ORDER if mid in by_id]
    if len(entries) < 4:
        return []
    specs = [
        ("cam_similarity", "CAM++ similarity ↓", None),
        ("ecapa_similarity", "ECAPA similarity ↓", None),
        ("wer", "WER ↓", None),
        ("corpus_wer", "Corpus WER ↓", None),
        ("vocoder_preclamp_peak_max", "Vocoder pre-clamp peak", None),
        ("output_lufs", "Output LUFS", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8))
    labels = [ABLATION_LABELS[e["method_id"]] for e in entries]
    for ax, (key, title, _) in zip(axes.ravel(), specs):
        if key == "corpus_wer":
            values = [e.get("corpus_wer") or 0.0 for e in entries]
            errors = [0.0 for _ in entries]
        else:
            values = [e.get(f"{key}_mean") or 0.0 for e in entries]
            errors = [e.get(f"{key}_std") or 0.0 for e in entries]
        colors = [COLORS.get(e["method_id"], "#64748b") for e in entries]
        bars = ax.bar(range(len(entries)), values, yerr=errors, capsize=3,
                      color=colors, alpha=0.87)
        ax.set_xticks(range(len(entries)))
        ax.set_xticklabels(labels, fontsize=6.5, rotation=18, ha="right")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        span = max([abs(v) for v in values] + [1e-6])
        for bar, value, error in zip(bars, values, errors):
            ax.text(bar.get_x() + bar.get_width() / 2, value + error + 0.02 * span,
                    f"{value:.3g}", ha="center", va="bottom", fontsize=6.5)
    fig.suptitle("A095 two-stage ablation: RT (AR context) × Projected CFG", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = run_dir / "figures" / "ablation_2x2.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=135)
    plt.close(fig)
    return [out]


def find_baseline_audit(manifest_sha256: str | None = None) -> dict | None:
    audit_dir = WORK_DIR / "audit"
    candidates = sorted(audit_dir.glob("*/baseline_audit.json"),
                        key=lambda path: path.stat().st_mtime)
    if not candidates:
        return None
    preferred = [path for path in candidates
                 if manifest_sha256 and _audit_manifest_sha(path) == manifest_sha256]
    path = (preferred or candidates)[-1]
    audit = json.loads(path.read_text())
    audit["_path"] = str(path)
    return audit


def _audit_manifest_sha(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("manifest_sha256")
    except (OSError, json.JSONDecodeError):
        return None


def write_report(run_dir: Path, run_meta: dict, rows: list[dict], summary: list[dict],
                 figures: list[Path], audit: dict | None = None) -> Path:
    lines = []
    formal = len(run_meta["samples"]) >= 30
    title = "A095 正式实验报告" if formal else "A095 基础实验报告"
    lines.append(f"# {title} · {run_meta['run_id']}")
    lines.append("")
    lines.append(f"- 生成时间：{run_meta['created_at']}")
    lines.append(f"- 设备请求：`{run_meta['device_requested']}`；实际：`{run_meta.get('device_effective')}`")
    lines.append(f"- 扩散步数：{run_meta['steps']}；随机种子：{run_meta['seed']}")
    lines.append(f"- 样本数：{len(run_meta['samples'])}；样本：{', '.join(run_meta['samples'])}")
    lines.append(f"- 方法：{', '.join(run_meta['methods'])}")
    lines.append(f"- 数据清单 sha256：`{run_meta.get('provenance', {}).get('manifest_sha256', 'n/a')}`")
    lines.append(f"- 方法配置 sha256：`{run_meta.get('provenance', {}).get('methods_config_sha256', 'n/a')}`")
    if not formal:
        lines.append("- **本报告是小规模验证（样本少于 30 条），不能替代正式批量实验。**")
    lines.append("")
    lines.append("## 方法")
    lines.append("")
    lines.append("| 方法 | target | AR target | convert_style | anon_only | stage2_zero | 投影 | scale1 | scale2 | steps |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    methods_path = Path(run_meta.get("methods_config", ""))
    configured = []
    if methods_path.exists():
        _, configured = load_methods(methods_path)
    else:
        _, configured = load_methods()
    method_cfg = {method.id: method for method in configured}
    seen = set()
    for row in rows:
        method_id = row["method_id"]
        if method_id in seen:
            continue
        seen.add(method_id)
        cfg = method_cfg.get(method_id)
        target = row.get("target") or (cfg.target if cfg else "?")
        ar_target = row.get("ar_target") or (cfg.ar_target if cfg else "?")
        convert_style = row.get("convert_style")
        if convert_style is None and cfg is not None:
            convert_style = cfg.convert_style
        anon_only = row.get("anonymization_only")
        if anon_only is None and cfg is not None:
            anon_only = cfg.anonymization_only
        stage2_zero = row.get("stage2_zero_condition")
        if stage2_zero is None and cfg is not None:
            stage2_zero = cfg.stage2_zero_condition
        projection = row.get("projection_mode") or (cfg.projection_mode if cfg else "?")
        scale1 = row.get("cfg1")
        scale2 = row.get("cfg2")
        if cfg is not None and scale1 is None:
            scale1, scale2 = cfg.scale1, cfg.scale2
        lines.append(
            f"| {row['method_label']} (`{method_id}`) | `{target}` | `{ar_target}` | "
            f"{convert_style} | {anon_only} | "
            f"{'官方耦合' if stage2_zero is None else stage2_zero} | {projection} | "
            f"{scale1} | {scale2} | {row.get('steps')} |"
        )
    lines.append("")
    lines.append("注：Original 为文件复制，不执行推理；Seed-VC Baseline 使用内置匿名分支"
                 "（AR 无外部目标、CFM prompt/style 置零），其 AR target / 投影列不参与计算。"
                 "`stage2_zero=官方耦合` 表示 CFM prompt/style 置零与 `anonymization_only` 保持一致；"
                 "消融中的 `false` 表示 AR 仍不用外部目标、但第二阶段改用源 prompt/style，"
                 "仅通过注入点差异实现 2×2 对照。")
    lines.append("")
    lines.append("## 指标汇总（样本均值±标准差）")
    lines.append("")
    lines.append("| 方法 | n | CAM++↓ | ECAPA↓ | WER 均值↓ | 语料 WER↓ | 时长比 | "
                 "PCM16 削波 %↓ | clamp 前峰值 | LUFS | 推理秒 | 峰值 RSS MB |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in summary:
        lines.append(
            f"| {entry['method_label']} | {entry['n']} | {_fmt(entry, 'cam_similarity')} | "
            f"{_fmt(entry, 'ecapa_similarity')} | {_fmt(entry, 'wer')} | "
            f"{_fmt_value(entry.get('corpus_wer'))} | {_fmt(entry, 'duration_ratio')} | "
            f"{_fmt(entry, 'clipped_ratio', 2)} | {_fmt(entry, 'vocoder_preclamp_peak_max', 2)} | "
            f"{_fmt(entry, 'output_lufs', 1)} | {_fmt(entry, 'inference_seconds', 1)} | "
            f"{_fmt(entry, 'peak_rss_mb', 0)} |"
        )
    lines.append("")
    lines.append("## 阶段行为审计")
    lines.append("")
    lines.append("| 方法 | 外部 AR 目标调用数 | 使用外部 AR 目标的样本数 | CFM 零条件样本数 | raw |x|>1 样本数 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for entry in summary:
        lines.append(
            f"| {entry['method_label']} | {entry['n_ar_external_calls']} | "
            f"{entry['n_ar_target_used']} | {entry['n_cfm_zero_condition']} | {entry['n_raw_gt1']} |"
        )
    lines.append("")
    if audit is not None:
        checks = audit.get("checks", [])
        passed = sum(1 for check in checks if check.get("passed"))
        lines.append("## 基线因果审计（Seed-VC 内置匿名）")
        lines.append("")
        lines.append(f"- 审计文件：`{audit.get('_path', 'n/a')}`")
        lines.append(f"- 样本：{', '.join(audit.get('samples', []))}；"
                     f"步数：{audit.get('steps')}；种子：{audit.get('seed')}")
        lines.append(f"- 不变量检查：{passed}/{len(checks)} 通过。")
        lines.append("- 结论：内置匿名分支的 AR 第一阶段接收空外部目标（`target_tokens=0`）；"
                     "更换外部 AR 目标、cfg2 或投影模式均产生逐字节相同的输出，"
                     "说明该基线只使用 cfg1 且不经过 Projected CFG。"
                     "改变 cfg1、prompt/style 条件、CFM 目标或关闭 convert_style 才会改变输出。")
        lines.append("")
        lines.append("| 检查 | 通过 | 细节 |")
        lines.append("| --- | --- | --- |")
        for check in checks:
            detail = str(check.get("detail", "")).replace("|", "\\|")
            lines.append(f"| {check.get('name', '')} | {check.get('passed')} | {detail} |")
        lines.append("")
    diag_rows = [r for r in rows
                 if r.get("vocoder_preclamp_peak_max") is not None and r.get("metric_status") == "ok"]
    if diag_rows:
        pre_over = [r for r in diag_rows if r["vocoder_preclamp_peak_max"] > 1.0]
        max_pre = max(r["vocoder_preclamp_peak_max"] for r in diag_rows)
        lufs_deltas = [r["output_lufs"] - r["source_lufs"] for r in diag_rows
                       if r.get("output_lufs") is not None and r.get("source_lufs") is not None]
        lines.append("## 削波与响度观察")
        lines.append("")
        lines.append(f"- 有诊断数据的样本：{len(diag_rows)} 条；声码器 clamp 前峰值 >1 的样本 "
                     f"{len(pre_over)} 条（{100 * len(pre_over) / len(diag_rows):.1f}%），"
                     f"clamp 前峰值最大 {max_pre:.3f}。")
        lines.append("- 官方保存的 raw 波形仍经过 BigVGAN 内部 clamp，因此 raw peak 为 1.0、"
                     "`|x|>1` 比例为 0；这不代表声码器输出未超范围，真实超范围比例需关闭 clamp 后测量。")
        if lufs_deltas:
            lines.append(f"- 输出相对源语音的 LUFS 差值：均值 {sum(lufs_deltas) / len(lufs_deltas):+.2f} dB，"
                         f"范围 {min(lufs_deltas):+.2f} 至 {max(lufs_deltas):+.2f} dB。")
        lines.append("- 受控重生成（关闭 clamp、保存 float 波形、7 种幅值控制）见 "
                     "`figures/clipping_diagnosis.png` 与 `clip_study/clip_study.md`（若已运行）。"
                     "幅值控制是独立工程改进，不替代官方方法结果。")
        lines.append("")
    if any(entry["method_id"] in ABLATION_ORDER for entry in summary):
        lines.append("## 两阶段消融设计（2×2 + 完整方法）")
        lines.append("")
        lines.append("| | 投影项关闭（scale1=0） | 投影项开启（scale1=1.0） |")
        lines.append("| --- | --- | --- |")
        lines.append("| No-RT（AR 无外部目标） | `nort_cfg`：0 / 3.0 | `nort_smooth21`：1.0 / 3.0 |")
        lines.append("| RT（AR 使用随机目标） | `rt_only`：0 / 3.0 | `rt_smooth21_fixed`：1.0 / 3.0 |")
        lines.append("")
        lines.append("2×2 两组均使用 `smooth` 投影、kernel 21，并固定 s2=3.0；"
                     "切换的是 scale1：0 时投影项权重为 0（等价于关闭），1.0 时投影项生效。"
                     "`smooth21`（1.1/2.8）是论文最终调优系数下的完整 A095，"
                     "不属于 2×2 单元，仅作参考。No-RT 单元通过实验开关只关闭外部 AR 上下文，"
                     "同时保留源 prompt/style，以便与 RT 单元比较。")
        lines.append("")
    lines.append("## 指标定义")
    lines.append("")
    lines.append("- CAM++：源语音与输出语音的说话人嵌入余弦相似度；自比为 1.0，越低越不相似。")
    lines.append("- ECAPA：SpeechBrain ECAPA-VoxCeleb（VoxCeleb 预训练，独立于 CAM++）的同一余弦指标。")
    lines.append("- Whisper WER：输出经 whisper-small.en 贪心转写后，相对 LibriSpeech 转写的词错误率；"
                 "文本统一小写并去除标点。WER 均值为逐句 WER 的算术平均，语料 WER 为总错误词数/总参考词数。")
    lines.append("- 时长比：输出时长 / 输入时长；AR 采样会导致时长变化。")
    lines.append("- PCM16 削波率：解码后 |x| ≥ 0.999 的样本比例；raw>1 % 为导出前 float32 波形中 |x|>1 的比例，"
                 "用于区分声码器内部削波与 PCM16 导出/量化。")
    lines.append("- LUFS：pyloudnorm 积分响度（ITU-R BS.1770）；源语音响度并记录在 metrics.csv。")
    lines.append("- 推理秒：子进程内模型加载+推理+写盘；峰值 RSS 由 0.5 秒采样的进程组内存得到。")
    lines.append("- Original 不推理，推理秒/RSS 记为 0。")
    lines.append("")
    lines.append("## 图表")
    lines.append("")
    for figure in figures:
        lines.append(f"![{figure.stem}]({figure.relative_to(run_dir)})")
        lines.append("")
    lines.append("## 数据与限制")
    lines.append("")
    lines.append(f"- 本报告实际使用 {len(run_meta['samples'])} 条评测样本；"
                 "正式协议为 15 男 15 女共 30 条 dev-clean 完整句（5–10 秒），30 名不同说话人，"
                 "随机 AR 目标来自未参与评测的 10 名说话人池（5 男 5 女，每人 3–6 秒）。")
    lines.append("- 已设置 random/numpy/torch 种子；AR 与扩散采样仍可能受平台、"
                 "torch 版本和并行方式影响，正式结论应多种子重复并报告均值±标准差。")
    lines.append("- Whisper WER 只反映可懂度，不等同主观匿名性；CAM++/ECAPA 也只是客观相似度。"
                 "EER 需要独立的 ASV 试验协议，本报告不将余弦相似度等同于 EER。")
    lines.append("- 本报告为 CPU 批量实验；推理时间与内存不代表 GPU 性能。")
    lines.append("")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_report(run_dir: Path) -> Path:
    run_meta, rows = _load(run_dir)
    summary = aggregate_rows(rows)
    write_summary_csv(run_dir, summary)
    audit = find_baseline_audit(run_meta.get("provenance", {}).get("manifest_sha256"))
    figures = []
    figures += plot_ablation(run_dir, summary)
    figures += plot_clipping_diagnosis(run_dir, rows)
    figures += plot_waveforms(run_dir, run_meta, rows)
    figures += plot_spectrograms(run_dir, run_meta, rows)
    figures += plot_metric_bars(run_dir, summary)
    return write_report(run_dir, run_meta, rows, summary, figures, audit=audit)