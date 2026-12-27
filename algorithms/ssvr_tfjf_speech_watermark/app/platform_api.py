"""Platform adapter for the course algorithm-research platform.

The platform (``algorithm_research_frontend``) calls every method over plain
HTTP with ``multipart/form-data``:

    POST <endpoint>
        audio        : the uploaded file (field name = ``inputs[].name``)
        method_id    : method identifier string
        parameters   : JSON string holding the extra parameters

and expects

    200  {"message": "...", "artifacts": [{"kind", "label", "filename", "url"}]}
    4xx  {"error": "user readable explanation"}

Result files are written to a scratch directory and served back through
``GET /api/platform/files/{name}``.  They are deleted once they are older than
``FILE_TTL_SECONDS`` so a long-running instance never fills the disk.

The parameter schema below is the single source of truth for the adapter; the
published method JSON (``public/methods/ssvr_tfjf_speech_watermark.json``)
mirrors it field for field.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from wm.attacks import apply_attack, mp3_compress, wechat_like_recompress
from wm.metrics import ber, payload_capacity_bps, pesq, snr_db
from wm.watermark import embed_watermark, extract_watermark

FS = 16000
LF = 320

#: results are readable for one hour, then removed
FILE_TTL_SECONDS = int(os.environ.get("PLATFORM_FILE_TTL", "3600"))

SCRATCH = Path(
    os.environ.get("PLATFORM_SCRATCH_DIR", str(Path(tempfile.gettempdir()) / "ssvr_platform_files"))
)

METHOD_ID = "ssvr_tfjf_speech_watermark"

#: attack names offered by the method JSON; ``none`` means "do not attack"
ATTACK_CHOICES: List[str] = [
    "none",
    "RS",
    "RQ",
    "EA",
    "LF4",
    "N20",
    "N30",
    "AS1.1",
    "MP364",
    "J1/10",
    "TS1.1",
    "PS1.1",
    "WECHAT",
]

#: name -> (type, default, min, max, max_length)
PARAM_SPECS: Dict[str, Dict[str, Any]] = {
    "payload": {"type": "text", "default": "LEGIT-2026", "max_length": 64},
    "sampling_interval": {"type": "integer", "default": 8, "min": 1, "max": 40},
    "embed_depth": {"type": "number", "default": 0.3, "min": 0.05, "max": 1.0},
    "adaptive_depth": {"type": "boolean", "default": True},
    "attack": {"type": "select", "default": "none"},
    "blind_detect": {"type": "boolean", "default": True},
}

router = APIRouter(prefix="/api/platform", tags=["platform-adapter"])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _ensure_scratch() -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return SCRATCH


def _cleanup_expired() -> None:
    """Drop scratch files that are older than the TTL."""
    try:
        now = time.time()
        for item in SCRATCH.glob("*"):
            try:
                if now - item.stat().st_mtime > FILE_TTL_SECONDS:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
            except OSError:
                continue
    except OSError:
        pass


def _write_scratch(name: str, data: bytes) -> str:
    _ensure_scratch()
    path = SCRATCH / name
    path.write_bytes(data)
    return name


def _text_to_bits(text: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(text.encode("utf-8"), dtype=np.uint8))
    return bits.astype(np.int8)


def _bits_to_text(bits: np.ndarray) -> str:
    arr = (np.asarray(bits) > 0).astype(np.uint8)
    n = (len(arr) // 8) * 8
    if n == 0:
        return ""
    return bytes(np.packbits(arr[:n])).decode("utf-8", errors="replace").rstrip("\x00")


def _parse_parameters(raw: str) -> Tuple[Dict[str, Any], List[str]]:
    """Parse the ``parameters`` JSON string and validate it against the schema.

    Returns ``(values, errors)``.  Unknown keys are ignored, which keeps the
    adapter forward compatible with the published method JSON.
    """
    errors: List[str] = []
    try:
        parsed = json.loads(raw) if raw and raw.strip() else {}
    except (ValueError, TypeError):
        return {}, ["参数 parameters 不是合法的 JSON。"]
    if not isinstance(parsed, dict):
        return {}, ["参数 parameters 必须是 JSON 对象。"]

    values: Dict[str, Any] = {}
    for name, spec in PARAM_SPECS.items():
        if name not in parsed or parsed[name] is None or parsed[name] == "":
            values[name] = spec["default"]
            continue
        value = parsed[name]
        kind = spec["type"]
        if kind == "boolean":
            if isinstance(value, bool):
                values[name] = value
            elif isinstance(value, str) and value.lower() in ("true", "false"):
                values[name] = value.lower() == "true"
            else:
                errors.append(f"{name} 需要是布尔值。")
        elif kind == "integer":
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                errors.append(f"{name} 需要是整数。")
                continue
            if spec["min"] is not None and ivalue < spec["min"]:
                errors.append(f"{name} 不能小于 {spec['min']}。")
            elif spec["max"] is not None and ivalue > spec["max"]:
                errors.append(f"{name} 不能大于 {spec['max']}。")
            else:
                values[name] = ivalue
        elif kind == "number":
            try:
                fvalue = float(value)
            except (TypeError, ValueError):
                errors.append(f"{name} 需要是数值。")
                continue
            if spec["min"] is not None and fvalue < spec["min"]:
                errors.append(f"{name} 不能小于 {spec['min']}。")
            elif spec["max"] is not None and fvalue > spec["max"]:
                errors.append(f"{name} 不能大于 {spec['max']}。")
            else:
                values[name] = fvalue
        elif kind == "select":
            if value in ATTACK_CHOICES:
                values[name] = value
            else:
                errors.append(f"{name} 的取值不在允许范围内。")
        else:  # text
            if not isinstance(value, str):
                errors.append(f"{name} 需要是字符串。")
            elif len(value) > spec.get("max_length", 2000):
                errors.append(f"{name} 超过 {spec.get('max_length')} 字上限。")
            else:
                values[name] = value
    return values, errors


def _apply_selected_attack(name: str, signal: np.ndarray, rounds: int = 1) -> np.ndarray:
    if name == "none":
        return signal
    if name == "WECHAT":
        return wechat_like_recompress(signal, FS, bitrate=64, rounds=rounds)
    if name == "MP364":
        return mp3_compress(signal, FS, bitrate=64)
    return apply_attack(name, signal, FS)


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@router.post("/process")
async def platform_process(
    request: Request,
    audio: UploadFile = File(...),
    method_id: str = Form(""),
    parameters: str = Form("{}"),
):
    """Embed a watermark into the uploaded speech and return the artifacts.

    The response follows the platform contract: ``message`` plus a list of
    ``artifacts`` that each carry a publicly reachable ``url``.
    """
    _cleanup_expired()

    if method_id and method_id != METHOD_ID:
        return JSONResponse(
            {"error": f"未知的方法 ID：{method_id}。"},
            status_code=400,
        )

    values, errors = _parse_parameters(parameters)
    if errors:
        return JSONResponse({"error": "；".join(errors)}, status_code=400)

    data = await audio.read()
    if not data:
        return JSONResponse({"error": "上传的音频文件为空。"}, status_code=400)

    from app.server import (  # local import: avoids a circular import at module load
        _DTCWT,
        _decode_audio,
        _wav_bytes,
        _build_cfg,
    )

    try:
        x = _decode_audio(data, audio.filename or "")
    except Exception as exc:  # undecodable upload
        return JSONResponse({"error": f"无法解码该音频文件：{exc}"}, status_code=400)

    n_frames = len(x) // LF
    if n_frames < 1:
        return JSONResponse({"error": "音频太短，至少需要 1 帧（20 ms）。"}, status_code=400)

    payload_text = str(values["payload"]).strip() or "LEGIT-2026"
    tb = _text_to_bits(payload_text)
    if len(tb) > n_frames:
        return JSONResponse(
            {"error": f"载荷过长：需要 {len(tb)} bit，该音频仅能容纳 {n_frames} bit。"},
            status_code=400,
        )

    bits = np.zeros(n_frames, dtype=np.int8)
    bits[: len(tb)] = tb

    j = int(values["sampling_interval"])
    d = float(values["embed_depth"])
    adaptive = bool(values["adaptive_depth"])
    attack = str(values["attack"])

    cfg = _build_cfg(j, d, adaptive, n_frames)
    try:
        res = embed_watermark(x, cfg, bits=bits, dtcwt=_DTCWT)
    except Exception as exc:
        return JSONResponse({"error": f"嵌入水印失败：{exc}"}, status_code=500)

    attacked = _apply_selected_attack(attack, res.signal)

    report: Dict[str, Any] = {
        "method_id": METHOD_ID,
        "carrier_filename": audio.filename or "",
        "payload_text": payload_text,
        "attack_applied": attack,
        "parameters": values,
        "metrics": {
            "snr_db": round(snr_db(x, res.signal), 4),
            "pesq": pesq(x, res.signal, FS),
            "ber_percent": round(ber(res.bits, res.bits), 4),
            "n_bits": int(len(res.bits)),
            "n_frames": int(n_frames),
            "duration_sec": round(len(x) / FS, 3),
            "payload_capacity_bps": payload_capacity_bps(FS, LF),
        },
    }

    if values["blind_detect"]:
        det = extract_watermark(attacked, cfg, dtcwt=_DTCWT)
        ssvr = np.asarray(det["ssvr"], dtype=float)
        dev = np.abs(ssvr - 1.0)
        dev_ratio = float(np.mean(dev > 0.15)) if len(dev) else 0.0
        report["blind_detection"] = {
            "detected": bool(dev_ratio > 0.50),
            "ssvr_dev_ratio": round(dev_ratio, 4),
            "ssvr_mean_abs_dev": round(float(np.mean(dev)) if len(dev) else 0.0, 4),
            "decoded_text": _bits_to_text(det["bits"][: len(tb)]),
            "ber_percent": round(ber(res.bits, det["bits"]), 4),
            "threshold": 0.50,
            "dev_margin": 0.15,
        }
        report["metrics"]["ber_percent"] = report["blind_detection"]["ber_percent"]

    base = str(request.base_url).rstrip("/")

    wav_name = _write_scratch(
        f"{METHOD_ID}_{int(time.time() * 1000)}.wav", _wav_bytes(attacked)
    )
    report_name = _write_scratch(
        f"{METHOD_ID}_{int(time.time() * 1000)}.json",
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
    )

    label = "嵌入水印的语音" if attack == "none" else f"嵌入水印并施加 {attack} 攻击后的语音"
    artifacts = [
        {
            "kind": "audio",
            "label": label,
            "filename": "watermarked.wav",
            "url": f"{base}/api/platform/files/{wav_name}",
        },
        {
            "kind": "json",
            "label": "水印检测与质量指标报告",
            "filename": "report.json",
            "url": f"{base}/api/platform/files/{report_name}",
        },
    ]

    return JSONResponse(
        {
            "message": (
                f"水印嵌入完成：SNR {report['metrics']['snr_db']} dB，"
                f"盲检测{'检出' if report.get('blind_detection', {}).get('detected') else '未检出'}水印。"
            ),
            "artifacts": artifacts,
            "metrics": report["metrics"],
        }
    )


@router.get("/files/{name}")
def platform_file(name: str):
    """Serve a generated result file."""
    _cleanup_expired()
    safe = os.path.basename(name)
    path = SCRATCH / safe
    if not path.is_file():
        return JSONResponse({"error": "结果文件不存在或已过期。"}, status_code=404)
    media = "application/json" if safe.endswith(".json") else "audio/wav"
    return FileResponse(str(path), media_type=media, filename=safe)


@router.get("/manifest")
def platform_manifest():
    """Self-describing endpoint used by the README and by the platform PR."""
    return {
        "method_id": METHOD_ID,
        "endpoint": "/api/platform/process",
        "content_type": "multipart/form-data",
        "file_field": "audio",
        "parameters": {
            name: {
                "type": spec["type"],
                "default": spec["default"],
                "min": spec.get("min"),
                "max": spec.get("max"),
                "max_length": spec.get("max_length"),
                "options": ATTACK_CHOICES if spec["type"] == "select" else None,
            }
            for name, spec in PARAM_SPECS.items()
        },
        "attack_choices": ATTACK_CHOICES,
        "sample_rate": FS,
        "frame_len": LF,
        "payload_capacity_bps": payload_capacity_bps(FS, LF),
        "file_ttl_seconds": FILE_TTL_SECONDS,
    }
