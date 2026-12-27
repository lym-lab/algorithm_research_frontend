"""FastAPI backend for the SSVR/TFJF speech-watermarking demo system.

Endpoints
    GET  /                     demo web UI
    GET  /api/health           liveness probe (used by the cloud deployment)
    GET  /api/config           default parameters + available options
    GET  /api/demo             one-click demo (built-in carrier, embed + attacks)
    GET  /api/sample.wav       download the built-in demo carrier
    POST /api/embed            embed a watermark into an uploaded audio file
    POST /api/detect           extract the watermark from an uploaded audio file
    POST /api/attack           apply a named CPO and report the metrics
    POST /api/simulate         run a batch of attacks on one file (bar chart)
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.platform_api import router as platform_router  # noqa: E402

from wm.attacks import (  # noqa: E402
    COMMON_ATTACKS,
    DESYNC_ATTACKS,
    apply_attack,
    mp3_compress,
    wechat_like_recompress,
)
from wm.dtcwt import DTCWT  # noqa: E402
from wm.features import WatermarkConfig  # noqa: E402
from wm.metrics import ber, payload_capacity_bps, pesq, snr_db  # noqa: E402
from wm.sample import load_demo_carrier  # noqa: E402
from wm.watermark import embed_watermark, extract_watermark  # noqa: E402

FS = 16000
LF = 320

#: 盲检测判决参数。嵌入把每一帧的 SSVR 推到 1 的两侧（bit=0 → SSVR ≤ 1-d，
#: bit=1 → SSVR > 1+d），因此「SSVR 偏离 1 超过 margin 的帧占比」是一个与载荷
#: 内容无关的统计量：干净语音约 0.20，含水印语音（含常见攻击后）约 0.64~1.00。
DEV_MARGIN = 0.15
DET_THRESHOLD = 0.50

app = FastAPI(title="SSVR-TFJF 语音水印复现系统", version="1.0.0")

# The course algorithm-research platform calls this service from its own
# origin (a different host, so the browser needs an explicit CORS grant).
# Credentials are never used by that call, therefore a wildcard origin is
# safe here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(platform_router)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_DTCWT = DTCWT(3)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _decode_audio(data: bytes, filename: str = "") -> np.ndarray:
    """Decode an uploaded file to mono 16 kHz float audio."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd

    x = None
    fs = FS
    try:
        x, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        # fall back to the MP3 decoder used for the attacks
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(data)
            tmp = tf.name
        try:
            from wm.attacks import _decode_mp3

            x = _decode_mp3(tmp, FS)
            fs = FS
        finally:
            os.unlink(tmp)
    if x is None:
        raise ValueError("无法解码音频文件")
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != FS:
        g = gcd(FS, int(fs))
        x = resample_poly(x, FS // g, int(fs) // g)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1.0:
        x = x / peak
    return x


def _wav_bytes(x: np.ndarray) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), FS, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _text_to_bits(text: str) -> np.ndarray:
    data = text.encode("utf-8")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return bits.astype(np.int8)


def _bits_to_text(bits: np.ndarray) -> str:
    arr = (np.asarray(bits) > 0).astype(np.uint8)
    n = (len(arr) // 8) * 8
    if n == 0:
        return ""
    # the payload is zero-padded up to the frame count, so trailing NUL bytes
    # are padding and must not be shown as part of the recovered text
    return bytes(np.packbits(arr[:n])).decode("utf-8", errors="replace").rstrip("\x00")


def _build_cfg(
    j: int,
    d: Optional[float],
    adaptive: bool,
    n_bits: int,
    recon_mode: str = "paper",
) -> WatermarkConfig:
    return WatermarkConfig(
        n_bits=n_bits,
        frame_len=LF,
        fs=FS,
        sampling_interval=j,
        embed_depth=None if adaptive else d,
        dtcwt_levels=3,
    )


def _waveform(x: np.ndarray, points: int = 600) -> List[float]:
    """Down-sample a waveform for the browser chart."""
    if len(x) == 0:
        return []
    n = min(points, len(x))
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return [round(float(v), 6) for v in x[idx]]


def _spectrum(x: np.ndarray, points: int = 64) -> List[float]:
    from scipy.signal import welch

    if len(x) < 256:
        return []
    f, p = welch(x, FS, nperseg=512)
    n = min(points, len(p))
    idx = np.linspace(0, len(p) - 1, n).astype(int)
    peak = float(np.max(p[idx])) or 1.0
    return [round(float(10 * np.log10(max(v, 1e-12) / peak)), 2) for v in p[idx]]


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    if (STATIC_DIR / "index.html").exists():
        return FileResponse(str(STATIC_DIR / "index.html"))
    return JSONResponse({"message": "静态页面缺失"})


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "ssvr-tfjf-watermark",
        "fs": FS,
        "frame_len": LF,
        "payload_capacity_bps": payload_capacity_bps(FS, LF),
    }


@app.get("/api/config")
def config():
    return {
        "fs": FS,
        "frame_len": LF,
        "max_bits": 500,
        "payload_capacity_bps": payload_capacity_bps(FS, LF),
        "j_options": [1, 2, 4, 8, LF // 16, LF // 8, LF // 4, LF // 2],
        "d_options": [0.1, 0.2, 0.3, 0.4, 0.5],
        "common_attacks": COMMON_ATTACKS,
        "desync_attacks": DESYNC_ATTACKS,
    }


#: fast subset used by the one-click demo (``?full=1`` runs all 14 + 10)
DEMO_ATTACKS = ["RS", "RQ", "EA", "LF4", "N20", "AS1.1", "MP364",
                "J1/10", "TS1.1", "PS1.1"]


@app.get("/api/sample.wav")
def api_sample():
    """Download the built-in demo carrier."""
    x, _ = load_demo_carrier(ROOT, FS)
    return Response(
        content=_wav_bytes(x),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="sample.wav"'},
    )


@app.get("/api/demo")
def api_demo(full: bool = False, payload: str = "LEGIT-2026", j: int = 8):
    """One-click demo: embed -> blind extraction -> a batch of attacks.

    Uses a real THCHS-30 utterance when the dataset is present and the
    built-in synthetic carrier otherwise, so the demo also works from a fresh
    clone (the audio data is not part of the repository).
    """
    x, source = load_demo_carrier(ROOT, FS)
    n_frames = len(x) // LF
    if n_frames < 1:
        raise ValueError("样例音频太短")

    text = payload.strip() or "LEGIT-2026"
    tb = _text_to_bits(text)
    if len(tb) > n_frames:
        raise ValueError(f"载荷过长：需要 {len(tb)} bit，仅能容纳 {n_frames} bit")
    bits = np.zeros(n_frames, dtype=np.int8)
    bits[: len(tb)] = tb

    cfg = _build_cfg(j, 0.3, True, n_frames)
    res = embed_watermark(x, cfg, bits=bits, dtcwt=_DTCWT)
    det = extract_watermark(res.signal, cfg, dtcwt=_DTCWT)

    attacks = list(COMMON_ATTACKS) + list(DESYNC_ATTACKS) if full else DEMO_ATTACKS
    rows = []
    for atk in attacks:
        y = apply_attack(atk, res.signal, FS)
        d2 = extract_watermark(y, cfg, dtcwt=_DTCWT)
        rows.append({
            "attack": atk,
            "group": "common" if atk in COMMON_ATTACKS else "desync",
            "ber_percent": round(ber(res.bits, d2["bits"]), 4),
        })
    y = wechat_like_recompress(res.signal, FS, bitrate=64, rounds=2)
    d3 = extract_watermark(y, cfg, dtcwt=_DTCWT)
    rows.append({
        "attack": "WECHAT×2",
        "group": "real-world",
        "ber_percent": round(ber(res.bits, d3["bits"]), 4),
    })

    def _mean(group: str) -> float:
        vals = [r["ber_percent"] for r in rows if r["group"] == group]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return JSONResponse({
        "source": source,
        "payload_text": text,
        "decoded_text": _bits_to_text(det["bits"][: len(tb)]),
        "metrics": {
            "snr_db": round(snr_db(x, res.signal), 4),
            "pesq": pesq(x, res.signal, FS),
            "ber_percent": round(ber(res.bits, det["bits"]), 4),
            "n_bits": int(len(res.bits)),
            "n_frames": int(n_frames),
            "duration_sec": round(len(x) / FS, 3),
            "payload_capacity_bps": payload_capacity_bps(FS, LF),
        },
        "summary": {
            "common_mean_percent": _mean("common"),
            "desync_mean_percent": _mean("desync"),
            "real_world_percent": _mean("real-world"),
        },
        "waveform": {
            "original": _waveform(x),
            "watermarked": _waveform(res.signal),
            "difference": _waveform(np.abs(x - res.signal)),
        },
        "spectrum": {"original": _spectrum(x), "watermarked": _spectrum(res.signal)},
        "rows": rows,
    })


@app.post("/api/embed")
async def api_embed(
    file: UploadFile = File(...),
    j: int = Form(8),
    d: float = Form(0.3),
    adaptive: bool = Form(True),
    payload: str = Form(""),
    seed: int = Form(20260315),
    recon_mode: str = Form("paper"),
):
    data = await file.read()
    x = _decode_audio(data, file.filename or "")
    n_frames = len(x) // LF
    if n_frames < 1:
        raise ValueError("音频太短")

    bits = None
    payload_text = ""
    if payload.strip():
        payload_text = payload.strip()
        tb = _text_to_bits(payload_text)
        if len(tb) > n_frames:
            raise ValueError(f"载荷过长：需要 {len(tb)} bit，仅能容纳 {n_frames} bit")
        bits = np.zeros(n_frames, dtype=np.int8)
        bits[: len(tb)] = tb
    n_bits = n_frames if bits is None else n_frames
    cfg = _build_cfg(j, d, adaptive, n_bits, recon_mode)
    cfg.seed = seed

    res = embed_watermark(x, cfg, bits=bits, dtcwt=_DTCWT, recon_mode=recon_mode)

    payload_snr = snr_db(x, res.signal)
    payload_pesq = pesq(x, res.signal, FS)
    det = extract_watermark(res.signal, cfg, dtcwt=_DTCWT)
    payload_ber = ber(res.bits, det["bits"])

    return JSONResponse(
        {
            "metrics": {
                "snr_db": round(payload_snr, 4),
                "pesq": payload_pesq,
                "ber_percent": round(payload_ber, 4),
                "payload_capacity_bps": payload_capacity_bps(FS, LF),
                "n_bits": int(len(res.bits)),
                "n_frames": int(n_frames),
                "duration_sec": round(len(x) / FS, 3),
                "depth_histogram": res.summary()["depth_histogram"],
                "ssvr_mean_before": round(float(np.mean(res.ssvr_before)), 4),
                "ssvr_mean_after": round(float(np.mean(res.ssvr_after)), 4),
            },
            "payload_text": payload_text,
            "decoded_text": _bits_to_text(det["bits"][: len(_text_to_bits(payload_text))])
            if payload_text
            else "",
            "waveform": {
                "original": _waveform(x),
                "watermarked": _waveform(res.signal),
                "difference": _waveform(np.abs(x - res.signal)),
            },
            "spectrum": {"original": _spectrum(x), "watermarked": _spectrum(res.signal)},
        }
    )


@app.post("/api/embed/download")
async def api_embed_download(
    file: UploadFile = File(...),
    j: int = Form(8),
    d: float = Form(0.3),
    adaptive: bool = Form(True),
    payload: str = Form(""),
    seed: int = Form(20260315),
    recon_mode: str = Form("paper"),
):
    data = await file.read()
    x = _decode_audio(data, file.filename or "")
    n_frames = len(x) // LF
    if n_frames < 1:
        raise ValueError("音频太短")
    bits = None
    if payload.strip():
        tb = _text_to_bits(payload.strip())
        if len(tb) > n_frames:
            raise ValueError("载荷过长")
        bits = np.zeros(n_frames, dtype=np.int8)
        bits[: len(tb)] = tb
    cfg = _build_cfg(j, d, adaptive, n_frames, recon_mode)
    cfg.seed = seed
    res = embed_watermark(x, cfg, bits=bits, dtcwt=_DTCWT, recon_mode=recon_mode)
    return Response(
        content=_wav_bytes(res.signal),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="watermarked.wav"'},
    )


@app.post("/api/detect")
async def api_detect(
    file: UploadFile = File(...),
    j: int = Form(8),
    n_bits: int = Form(500),
    reference: Optional[UploadFile] = File(None),
):
    data = await file.read()
    x = _decode_audio(data, file.filename or "")
    cfg = _build_cfg(j, None, True, n_bits)
    det = extract_watermark(x, cfg, dtcwt=_DTCWT)

    # 盲检测判决：只看 SSVR 偏离 1 的帧占比，与载荷内容无关
    ssvr = np.asarray(det["ssvr"], dtype=float)
    dev = np.abs(ssvr - 1.0)
    dev_ratio = float(np.mean(dev > DEV_MARGIN)) if len(dev) else 0.0
    detected = bool(dev_ratio > DET_THRESHOLD)

    out = {
        "n_frames": int(len(det["bits"])),
        "bits": "".join(str(int(b)) for b in det["bits"]),
        "ssvr_mean": round(float(np.mean(det["ssvr"])), 4),
        "ssvr_hist": _histogram(det["ssvr"]),
        "decoded_text": _bits_to_text(det["bits"]),
        "detected": detected,
        "evidence": {
            "ssvr_dev_ratio": round(dev_ratio, 4),
            "ssvr_mean_abs_dev": round(float(dev.mean()), 4) if len(dev) else 0.0,
            "dev_margin": DEV_MARGIN,
            "threshold": DET_THRESHOLD,
            "ones_ratio": round(float(np.mean(np.asarray(det["bits"]) > 0)), 4),
        },
    }

    if reference is not None and reference.filename:
        ref_data = await reference.read()
        ref = _decode_audio(ref_data, reference.filename)
        n = min(len(ref), len(x))
        out["snr_db"] = round(snr_db(ref[:n], x[:n]), 4)
        p = pesq(ref[:n], x[:n], FS)
        out["pesq"] = p
        out["waveform"] = {"original": _waveform(ref[:n]), "received": _waveform(x[:n])}
    return JSONResponse(out)


def _histogram(values: np.ndarray, bins: int = 20) -> List[Dict]:
    values = np.asarray(values, dtype=float)
    hist, edges = np.histogram(values, bins=bins)
    return [
        {"x": round(float((edges[i] + edges[i + 1]) / 2), 4), "count": int(hist[i])}
        for i in range(len(hist))
    ]


@app.post("/api/attack")
async def api_attack(
    file: UploadFile = File(...),
    attack: str = Form("N30"),
    j: int = Form(8),
    d: float = Form(0.3),
    adaptive: bool = Form(True),
    rounds: int = Form(1),
):
    data = await file.read()
    x = _decode_audio(data, file.filename or "")
    n_frames = max(1, len(x) // LF)
    cfg = _build_cfg(j, d, adaptive, n_frames)
    res = embed_watermark(x, cfg, dtcwt=_DTCWT)

    if attack == "WECHAT":
        y = wechat_like_recompress(res.signal, FS, bitrate=64, rounds=rounds)
    elif attack == "MP3X":
        y = mp3_compress(res.signal, FS, bitrate=64)
    else:
        y = apply_attack(attack, res.signal, FS)

    det = extract_watermark(y, cfg, dtcwt=_DTCWT)
    return JSONResponse(
        {
            "attack": attack,
            "ber_percent": round(ber(res.bits, det["bits"]), 4),
            "snr_db": round(snr_db(x, y), 4),
            "pesq": pesq(x, y, FS),
            "waveform": {"watermarked": _waveform(res.signal), "attacked": _waveform(y)},
        }
    )


@app.post("/api/simulate")
async def api_simulate(
    file: UploadFile = File(...),
    j: int = Form(8),
    d: float = Form(0.3),
    adaptive: bool = Form(True),
    payload: str = Form("LEGIT-2026"),
):
    """Run every common + de-synchronisation attack and return a BER table.

    The payload defaults to the same text payload used by ``/api/demo`` so that
    the attack table and the one-click demo report **the same numbers** for the
    same attack on the same carrier.  (Embedding random bits instead would make
    the two views disagree, because bit=0 and bit=1 are pushed to opposite
    sides of the decision boundary and do not degrade equally.)
    """
    data = await file.read()
    x = _decode_audio(data, file.filename or "")
    n_frames = max(1, len(x) // LF)
    cfg = _build_cfg(j, d, adaptive, n_frames)

    text = payload.strip() or "LEGIT-2026"
    tb = _text_to_bits(text)
    bits = np.zeros(n_frames, dtype=np.int8)
    bits[: len(tb)] = tb[:n_frames]
    res = embed_watermark(x, cfg, bits=bits, dtcwt=_DTCWT)

    rows = []
    for atk in COMMON_ATTACKS + DESYNC_ATTACKS:
        y = apply_attack(atk, res.signal, FS)
        det = extract_watermark(y, cfg, dtcwt=_DTCWT)
        rows.append(
            {
                "attack": atk,
                "group": "common" if atk in COMMON_ATTACKS else "desync",
                "ber_percent": round(ber(res.bits, det["bits"]), 4),
            }
        )
    y = wechat_like_recompress(res.signal, FS, bitrate=64, rounds=2)
    det = extract_watermark(y, cfg, dtcwt=_DTCWT)
    rows.append(
        {
            "attack": "WECHAT×2",
            "group": "real-world",
            "ber_percent": round(ber(res.bits, det["bits"]), 4),
        }
    )
    return JSONResponse({"rows": rows, "snr_db": round(snr_db(x, res.signal), 4)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        workers=int(os.environ.get("WORKERS", "2")),
    )
