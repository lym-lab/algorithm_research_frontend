"""E1–E3 批量攻击实验运行器与图表导出 (分工 B) — 直接调用 A 的真实引擎"""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .attacks import AttackSpec, apply_attack
from .audio_io import compute_file_sha256, read_stereo_wav, write_stereo_wav
from .boundary_smoothing import smooth_embedding_boundaries
from .engine_adapter import (
    WatermarkConfig,
    embed_audio,
    extract_audio,
    make_config,
    make_reframe_context,
    ServiceError,
)
from .metrics import compute_snr_db, evaluate_run

DEFAULT_ATTACK_SUITE: list[AttackSpec] = [
    AttackSpec("none", {}, seed=42),
    AttackSpec("awgn", {"snr_db": 20.0}, seed=42),
    AttackSpec("awgn", {"snr_db": 10.0}, seed=42),
    AttackSpec("amp_scale", {"factor": 0.8}, seed=42),
    AttackSpec("lpf", {"cutoff_hz": 4000.0, "order": 6}, seed=42),
    AttackSpec("jitter", {"ratio": 0.01}, seed=42),
    AttackSpec("jitter", {"ratio": 0.05}, seed=42),
    AttackSpec("fourier_resample", {"scale_percent": 90.0}, seed=42),
    AttackSpec("fourier_resample", {"scale_percent": 110.0}, seed=42),
    AttackSpec("time_scale", {"scale_percent": 90.0}, seed=42),
    AttackSpec("time_scale", {"scale_percent": 110.0}, seed=42),
    AttackSpec("pitch_scale", {"scale_percent": 90.0}, seed=42),
    AttackSpec("pitch_scale", {"scale_percent": 110.0}, seed=42),
]


def _attack_label(spec: AttackSpec) -> str:
    if not spec.params:
        return spec.name
    p = ",".join(f"{k}={v}" for k, v in sorted(spec.params.items()))
    return f"{spec.name}({p})"


def run_experiment_suite(
    wav_paths: list[Path],
    output_dir: Path,
    cfg: WatermarkConfig | None = None,
    payload_hex: str = "A1B2C3D4",
    attacks: list[AttackSpec] | None = None,
    reframe_modes: tuple[bool, ...] = (False, True),
    *,
    boundary_smoothing: bool = False,
) -> dict[str, Any]:
    """Evaluate the existing engine and export one record per attempted condition."""
    cfg = cfg or make_config()
    attacks = DEFAULT_ATTACK_SUITE if attacks is None else attacks
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    full_logs: list[dict[str, Any]] = []

    def record(context, *, attack, mode, status, elapsed, failure_reason=None,
               metrics=None, attack_snr_db=None, attack_snr_condition="not_evaluated", **details):
        row = {
            **context, "attack": _attack_label(attack) if attack is not None else status.upper(),
            "attack_name": attack.name if attack is not None else None,
            "attack_params": attack.params if attack is not None else None,
            "attack_seed": attack.seed if attack is not None else None,
            "mode": mode, "status": status,
            "total_blocks": metrics.total_blocks if metrics else 0,
            "valid_blocks": metrics.valid_blocks if metrics else 0,
            "extra_detected_blocks": metrics.extra_detected_blocks if metrics else None,
            "wrong_bits": metrics.wrong_bits if metrics else 0,
            "compared_bits": metrics.compared_bits if metrics else 0,
            "covered_payload_bits": metrics.covered_payload_bits if metrics else None,
            "ber_synced": metrics.ber_synced if metrics else None,
            "sync_rate": metrics.sync_success_rate if metrics else None,
            "coverage": metrics.coverage if metrics else None,
            "exact_match": metrics.exact_match if metrics else False,
            "id_status": metrics.id_status if metrics else "unavailable",
            "extracted_hex": metrics.details["recovered_hex"] if metrics else None,
            "attack_snr_db": attack_snr_db,
            "attack_snr_condition": attack_snr_condition,
            "time_s": round(elapsed, 4),
            "failure_reason": failure_reason,
        }
        full_logs.append({**row, "input_file": row["audio_file"], **details,
                          "metrics": asdict(metrics) if metrics else None})
        csv_row = {key: ("N/A" if value is None else value) for key, value in row.items()}
        if row["attack_params"] is not None:
            csv_row["attack_params"] = json.dumps(row["attack_params"], ensure_ascii=False, sort_keys=True)
        rows.append(csv_row)

    with tempfile.TemporaryDirectory() as tmpdir:
        for wav_path in wav_paths:
            context = {
                "audio_file": wav_path.name, "input_sha256": None,
                "embed_rate_bps": cfg.embed_rate_bps,
                "boundary_smoothing": boundary_smoothing,
                "expected_blocks": None, "expected_payload_bits": None,
                "snr_db": None, "snr_condition": "not_evaluated",
            }
            t0 = time.perf_counter()
            stage = "input"
            try:
                context["input_sha256"] = compute_file_sha256(wav_path)
                clean_audio, sr = read_stereo_wav(wav_path)
                orig_sample_count = len(clean_audio)
                stage = "embed"
                embed_res = embed_audio(clean_audio, sr, payload_hex, cfg)
                if not embed_res.ok or embed_res.audio is None:
                    record(context, attack=None, mode="embed", status="embed_failed",
                           elapsed=time.perf_counter() - t0,
                           failure_reason=f"{embed_res.error_code}: {embed_res.message}")
                    continue

                count = embed_res.metadata["repeat_count"]
                context.update(expected_blocks=count, expected_payload_bits=count * cfg.payload_bits)
                stage = "write"
                marked = embed_res.audio
                if boundary_smoothing:
                    length = cfg.frame_length(sr)
                    boundaries = range(length, embed_res.metadata["embedded_bits"] * length + 1, length)
                    marked = smooth_embedding_boundaries(clean_audio, marked, boundaries, sr)
                marked_wav = Path(tmpdir) / "marked.wav"
                write_stats = write_stereo_wav(marked_wav, marked, sr, allow_clip=not boundary_smoothing)
                reloaded_marked, sr2 = read_stereo_wav(marked_wav)
            except (OSError, ValueError, ServiceError) as exc:
                record(context, attack=None, mode="embed", status=f"{stage}_failed",
                       elapsed=time.perf_counter() - t0, failure_reason=f"{type(exc).__name__}: {exc}")
                continue

            embed_time = time.perf_counter() - t0
            context.update(snr_db=compute_snr_db(clean_audio, reloaded_marked),
                           snr_condition="aligned_host_vs_marked_pcm16_before_attack")
            for spec in attacks:
                try:
                    atk_res = apply_attack(reloaded_marked, sr2, spec)
                except Exception as exc:
                    for use_reframe in reframe_modes:
                        record(context, attack=spec,
                               mode="controlled_reframe" if use_reframe else "fixed",
                               status="attack_failed", elapsed=embed_time,
                               failure_reason=f"ATTACK_ERROR: {exc}", write_stats=write_stats)
                    continue

                aligned = (spec.name in ("none", "awgn", "amp_scale", "lpf")
                           and atk_res.sample_rate == sr2 and atk_res.audio.shape == reloaded_marked.shape)
                attack_snr = compute_snr_db(reloaded_marked, atk_res.audio) if aligned else None
                for use_reframe in reframe_modes:
                    reframe = make_reframe_context(original_sample_count=orig_sample_count) if use_reframe else None
                    t1 = time.perf_counter()
                    ext_res = extract_audio(atk_res.audio, atk_res.sample_rate, cfg, reframe=reframe)
                    metrics = evaluate_run(
                        payload_hex, ext_res, clean_audio, reloaded_marked,
                        embed_time + time.perf_counter() - t1, expected_blocks=count,
                    )
                    record(
                        context, attack=spec, mode="controlled_reframe" if use_reframe else "fixed",
                        status="evaluated" if ext_res.ok or ext_res.blocks else "extract_failed",
                        elapsed=metrics.time_s,
                        failure_reason=f"{metrics.failure_reason}: {ext_res.message}" if ext_res.error_code
                        else metrics.failure_reason,
                        metrics=metrics, attack_snr_db=attack_snr,
                        attack_snr_condition="aligned_marked_pcm16_vs_attacked" if aligned else "alignment_unverified",
                        orig_sample_count=orig_sample_count, write_stats=write_stats,
                        attack_metadata=atk_res.metadata, config=asdict(cfg), extract_ok=ext_res.ok,
                        extract_error_code=ext_res.error_code, failed_frame_index=ext_res.metadata.get("failed_frame_index"),
                    )

    csv_path = output_dir / "experiment_results.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    json_path = output_dir / "experiment_logs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_logs, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)

    chart_path = output_dir / "summary_chart.png"
    _plot_comparison(rows, chart_path)

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "chart_path": str(chart_path),
        "total_runs": len(rows),
    }


def _plot_comparison(rows: list[dict[str, Any]], chart_path: Path) -> None:
    valid_rows = [r for r in rows if r["sync_rate"] != "N/A"]
    if not valid_rows:
        return
    attack_order: list[str] = []
    for r in valid_rows:
        if r["attack"] not in attack_order:
            attack_order.append(r["attack"])

    fixed_sync, reframe_sync = [], []
    for atk in attack_order:
        f_sub = [r["sync_rate"] for r in valid_rows if r["attack"] == atk and r["mode"] == "fixed"]
        c_sub = [r["sync_rate"] for r in valid_rows if r["attack"] == atk and r["mode"] == "controlled_reframe"]
        fixed_sync.append(float(np.mean(f_sub)) if f_sub else np.nan)
        reframe_sync.append(float(np.mean(c_sub)) if c_sub else np.nan)

    x = np.arange(len(attack_order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - w / 2, fixed_sync, width=w, label="Fixed Framing", color="#94a3b8")
    ax.bar(x + w / 2, reframe_sync, width=w, label="Controlled Reframe", color="#2563eb")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Sync Success Rate")
    ax.set_title("LCBC Audio Watermark: Fixed vs Controlled Reframe SyncRate")
    ax.set_xticks(x)
    ax.set_xticklabels(attack_order, rotation=35, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
