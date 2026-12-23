import asyncio
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config

PAPER_TITLE = (
    "Voice Anonymization Made Simple: Training-Free Anonymization "
    "with Projected Classifier-Free Guidance"
)


def audio_stats(path: Path) -> dict:
    samples, samplerate = sf.read(str(path), always_2d=False)
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
    peak = float(np.max(np.abs(samples)) + 1e-12)
    return {
        "sample_rate": int(samplerate),
        "duration_sec": round(len(samples) / samplerate, 3),
        "rms_dbfs": round(20 * np.log10(rms), 2),
        "peak_dbfs": round(20 * np.log10(peak), 2),
        "clipped_ratio": round(float(np.mean(np.abs(samples) >= 0.999)), 6),
        "silent_ratio": round(float(np.mean(np.abs(samples) < 1e-4)), 6),
    }


def _run_campplus(source: Path, output: Path, raw_path: Path) -> tuple[dict | None, str | None]:
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{config.VENV_PYTHON.parent}:{environment.get('PATH', '')}",
            "OMP_NUM_THREADS": str(config.THREADS),
            "MKL_NUM_THREADS": str(config.THREADS),
            "PYTHONUNBUFFERED": "1",
        }
    )
    command = [
        str(config.VENV_PYTHON),
        str(config.METRICS_SCRIPT),
        "--source",
        str(source),
        "--output",
        str(output),
        "--json-out",
        str(raw_path),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=str(config.A095_ROOT),
            env=environment,
            capture_output=True,
            text=True,
            timeout=config.METRICS_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return None, f"CAM++ 指标计算超过 {config.METRICS_TIMEOUT_SEC} 秒。"
    except Exception as exc:
        return None, f"CAM++ 指标计算失败：{exc}"
    if result.returncode != 0 or not raw_path.exists():
        tail = (result.stderr or result.stdout or "").strip()[-400:]
        return None, f"CAM++ 指标计算失败：{tail or '无输出'}"
    try:
        return json.loads(raw_path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"CAM++ 指标结果无法解析：{exc}"


def _build_metrics(
    job,
    parameters: dict,
    effective: dict,
    source: Path,
    output: Path,
    timing: dict,
    raw: dict | None,
    raw_error: str | None,
) -> dict:
    source_stats = audio_stats(source)
    output_stats = audio_stats(output)
    cosine = None
    if raw and raw.get("cosine_source_output") is not None:
        cosine = round(float(raw["cosine_source_output"]), 6)
        source_stats = raw.get("audio", {}).get("source", source_stats)
        output_stats = raw.get("audio", {}).get("output", output_stats)

    similarity = {
        "metric": "CAM++ speaker embedding cosine",
        "source_output": cosine,
        "self_baseline": 1.0,
        "range": "约 -1 至 1；同一说话人自比为 1.0，数值越低表示输出与源说话人越不相似。",
        "note": "该数值是客观说话人相似度指标，不等同于完整的主观匿名性评估。",
    }
    if raw_error:
        similarity["error"] = raw_error

    return {
        "schema": "a095.metrics.v1",
        "method_id": config.METHOD_ID,
        "paper": {
            "title": PAPER_TITLE,
            "official_code": "https://github.com/xs125-stack/voice_anon_simple",
            "implementation": "官方 Seed-VC V2 管线 + 官方 A095 Projected CFG（CPU 适配版；具体预设见 effective_config）",
        },
        "job_id": job.id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_filename": job.source_filename,
        "parameters": parameters,
        "effective_config": effective,
        "speaker_similarity": similarity,
        "audio": {
            "source": source_stats,
            "output": output_stats,
        },
        "timing": {
            "queue_seconds": round(timing.get("queue_seconds", 0.0), 2),
            "inference_seconds": round(timing.get("inference_seconds", 0.0), 2),
            "metrics_seconds": round(timing.get("metrics_seconds", 0.0), 2),
            "total_seconds": round(timing.get("total_seconds", 0.0), 2),
        },
        "reverse_proxy_note": (
            "本结果由当前请求的输入音频真实推理产生。CPU 模式单任务顺序执行，"
            f"单文件上限 {config.MAX_INPUT_SEC:.1f} 秒，结果文件保留 {config.RETAIN_HOURS} 小时。"
        ),
    }


async def compute_metrics(
    job,
    parameters: dict,
    effective: dict,
    output_path: Path,
    timing: dict,
) -> dict:
    raw_path = job.work_dir / "campplus_raw.json"
    started = time.monotonic()
    raw, error = await asyncio.to_thread(_run_campplus, job.input_path, output_path, raw_path)
    metrics = _build_metrics(
        job, parameters, effective, job.input_path, output_path, timing, raw, error
    )
    metrics["timing"]["metrics_seconds"] = round(time.monotonic() - started, 2)
    metrics["timing"]["total_seconds"] = round(
        metrics["timing"]["queue_seconds"]
        + metrics["timing"]["inference_seconds"]
        + metrics["timing"]["metrics_seconds"],
        2,
    )
    return metrics