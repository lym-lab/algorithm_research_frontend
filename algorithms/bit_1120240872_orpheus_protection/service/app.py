"""ORPHEUS 保护算法服务（严格对齐 lym-lab/algorithm_research_frontend 算法接入规范 1.0）。

契约：POST /process，multipart/form-data:
  - audio: 音频文件（wav/mp3/m4a/flac 等，超过 10s 自动截断）
  - method_id: 方法标识
  - parameters: JSON 字符串 {"preset": "fast|standard|umx", "t": 迭代数}
成功返回 HTTP 200 JSON: {message, artifacts: [{kind, label, filename, url}]}
  - protected.wav (audio)、delta.wav (audio, ×50 放大试听)、comparison.png (image, 波形/语谱图)、report.json (json)
失败返回 4xx/5xx + 顶层 {"error": "..."}（前端 src/services/algorithms.js 直接读取 detail.error）。
文件保留与清理：每次请求输出存放在 service/files/<token>/，启动或超 24 小时自动清理过期目录。
启动：
  HF_ENDPOINT=https://hf-mirror.com uvicorn service.app:app --host 0.0.0.0 --port 8000
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio.functional as AF  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from scipy import signal as sig  # noqa: E402

from src.optimize import OrpheusConfig, protect  # noqa: E402

SR = 44100
MAX_SEC = 10
TTL_SECONDS = 24 * 3600
PRESETS = {
    "fast": dict(T=100, lr=0.03, lam_SEP=10.0, lam_VS=2.0, lam_CONT=5.0,
                 eot=True, id_on_vocals=True, alt_surrogate=False),
    "standard": dict(T=300, lr=0.03, lam_SEP=10.0, lam_VS=2.0, lam_CONT=5.0,
                     eot=True, id_on_vocals=True, alt_surrogate=False),
    "umx": dict(T=300, lr=0.03, lam_SEP=10.0, lam_VS=2.0, lam_CONT=5.0,
                eot=True, id_on_vocals=True, alt_surrogate=True),
}
_state = {"models": None, "umx": None}


def _find_default_ref() -> Path:
    for cand in [
        ROOT / "assets" / "farref_voc.wav",
        ROOT / "experiments" / "baseline" / "clips" / "farref_voc.wav",
    ]:
        if cand.is_file():
            return cand
    raise FileNotFoundError("未找到默认参考音频 assets/farref_voc.wav")


def ensure_models(need_umx: bool = False):
    if _state["models"] is None:
        from scripts.run_protect_smoke import GradEncoder
        from src.encoders import TorchaudioSSLEncoder
        from src.metrics import SISMetric
        from src.surrogates import BSRNNSurrogate

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sis = SISMetric(backend="resnetse", device=dev)
        encs = [GradEncoder(sis), TorchaudioSSLEncoder("hubert_base", device=dev)]
        if dev == "cuda":
            from src.encoders.whisper_enc import WhisperContentEncoder
            encs.append(WhisperContentEncoder(device=dev))
        _state["models"] = (BSRNNSurrogate(device=dev), encs, dev)
    sur, encs, dev = _state["models"]
    sur2 = None
    if need_umx:
        if _state["umx"] is None:
            from src.surrogates.umx_wrapper import UMXSurrogate
            _state["umx"] = UMXSurrogate(device=dev)
        sur2 = _state["umx"]
    return sur, sur2, encs, dev


def load_wav_44k(path: Path) -> torch.Tensor:
    """任意常见格式转 44.1kHz 单声道张量 (1, N)，超长截断至 MAX_SEC。"""
    tmp = path.with_suffix(".44k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
         "-ac", "1", "-ar", str(SR), str(tmp)],
        check=True,
    )
    w, _ = sf.read(tmp, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if len(w) == 0:
        raise ValueError("音频为空")
    t = torch.from_numpy(w[: MAX_SEC * SR]).unsqueeze(0)
    tmp.unlink(missing_ok=True)
    return t


def load_ref_44k(ref_path: Path, target_len: int, dev: str) -> torch.Tensor:
    w, s = sf.read(ref_path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    ref = torch.from_numpy(w).unsqueeze(0)
    if s != SR:
        ref = AF.resample(ref, s, SR)
    if ref.shape[-1] < target_len:
        rep = (target_len + ref.shape[-1] - 1) // ref.shape[-1]
        ref = ref.repeat(1, rep)
    return ref[:, :target_len].to(dev)


def save_comparison_png(x_np: np.ndarray, adv_np: np.ndarray, out_png: Path, snr: float, linf: float):
    """生成前端可直接预览的波形与时频语谱对比图（英文标注兼容无中文字体 Linux 服务器）。"""
    n = min(len(x_np), len(adv_np))
    x_np, adv_np = x_np[:n], adv_np[:n]
    d_np = adv_np - x_np
    t_axis = np.arange(n) / SR
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 4.8), dpi=140)
    panels = [
        (x_np, "Original Mix x", "#1E3A8A"),
        (adv_np, f"Protected x_adv (SNR={snr:.1f} dB)", "#0D9488"),
        (d_np * 50, f"Perturbation x50 (Linf={linf:.4f})", "#EA580C"),
    ]
    for col, (wav, title, color) in enumerate(panels):
        axes[0, col].plot(t_axis, wav, lw=0.35, color=color)
        axes[0, col].set_title(title, fontsize=9.5, fontweight="bold")
        axes[0, col].set_xlabel("Time (s)", fontsize=8)
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].grid(alpha=0.2)
        f, tt, S = sig.spectrogram(wav, SR, nperseg=1024, noverlap=768)
        axes[1, col].pcolormesh(tt, f / 1000.0, 10 * np.log10(S + 1e-10), shading="auto", cmap="magma")
        axes[1, col].set_xlabel("Time (s)", fontsize=8)
        axes[1, col].set_ylabel("Freq (kHz)", fontsize=8)
        axes[1, col].set_ylim(0, 16)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def cleanup_expired(base_dir: Path):
    now = time.time()
    for p in base_dir.iterdir():
        if p.is_dir() and (now - p.stat().st_mtime) > TTL_SECONDS:
            shutil.rmtree(p, ignore_errors=True)


app = FastAPI(title="ORPHEUS Protection Service", version="1.2.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

FILES = ROOT / "service" / "files"
FILES.mkdir(parents=True, exist_ok=True)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    # 对齐平台规范：失败时顶层返回 {"error": "..."}
    msg = exc.detail.get("error") if isinstance(exc.detail, dict) else str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": msg or "请求处理失败"})


@app.get("/")
def root():
    return {
        "service": "ORPHEUS Separation-Robust Proactive Defense",
        "presets": list(PRESETS.keys()),
        "endpoints": {"process": "POST /process", "health": "GET /health"},
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "models_loaded": _state["models"] is not None,
    }


@app.post("/process")
async def process(
    audio: UploadFile = File(...),
    method_id: str = Form("orpheus_protection"),
    parameters: str = Form("{}"),
):
    cleanup_expired(FILES)
    try:
        params = json.loads(parameters or "{}")
        if not isinstance(params, dict):
            raise ValueError("parameters 必须为 JSON 对象")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法 JSON 对象"})

    preset = str(params.get("preset", "fast"))
    if preset not in PRESETS:
        return JSONResponse(status_code=400, content={"error": f"未知 preset: {preset}，可选 {list(PRESETS)}"})
    cfg_kw = dict(PRESETS[preset])
    t_raw = params.get("steps", params.get("t"))
    if t_raw not in ("", None):
        try:
            t_override = int(t_raw)
        except Exception:
            return JSONResponse(status_code=400, content={"error": "迭代步数 steps 必须为整数"})
        if not (50 <= t_override <= 500):
            return JSONResponse(status_code=400, content={"error": "迭代步数 steps 应在 50–500 之间"})
        cfg_kw["T"] = t_override

    with tempfile.TemporaryDirectory() as td:
        # 避免将原始上传文件名拼进命令，统一使用安全内部名
        ext = Path(audio.filename or "input.wav").suffix.lower()
        if ext not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}:
            ext = ".bin"
        raw = Path(td) / f"upload{ext}"
        data = await audio.read()
        if len(data) > 50 * 2**20:
            return JSONResponse(status_code=400, content={"error": "音频超过 50MB 限制"})
        raw.write_bytes(data)
        try:
            x = load_wav_44k(raw)
        except Exception:
            return JSONResponse(status_code=400, content={"error": "音频解码失败，请上传常见音频格式（WAV/MP3/M4A/FLAC）"})

    try:
        sur, sur2, encs, dev = ensure_models(need_umx=cfg_kw.get("alt_surrogate", False))
        x_r = load_ref_44k(_find_default_ref(), x.shape[-1], dev)
        tok = uuid.uuid4().hex[:12]
        out_dir = FILES / tok
        out_dir.mkdir(parents=True)
        t0 = time.time()
        cfg = OrpheusConfig(**cfg_kw)
        x = x.to(dev)
        x_adv = protect(x, x_r, sur, encs, cfg, surrogate2=sur2)
        delta = x_adv - x
        snr = 10 * torch.log10((x**2).mean() / ((delta**2).mean() + 1e-12)).item()
        linf = delta.abs().max().item()

        x_np = x.cpu().numpy()[0]
        adv_np = x_adv.cpu().numpy()[0]
        d_np = delta.cpu().numpy()[0]

        sf.write(out_dir / "protected.wav", adv_np, SR)
        sf.write(out_dir / "delta.wav", np.clip(d_np * 50, -1, 1), SR)
        save_comparison_png(x_np, adv_np, out_dir / "comparison.png", snr, linf)
        report = {
            "method": "ORPHEUS (A023, USENIX Security 2026) 复现与改进",
            "method_id": method_id,
            "preset": preset,
            "T": cfg.T,
            "umx_dual_surrogate": cfg.alt_surrogate,
            "codec_eot": cfg.eot,
            "seconds": round(time.time() - t0, 1),
            "SNR_dB": round(snr, 2),
            "delta_Linf": round(linf, 5),
            "retention_hours": 24,
            "note": "delta.wav 为扰动×50 放大试听版；comparison.png 为波形与语谱对比图",
        }
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"算法推理失败：{exc}"})
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base = f"/files/{tok}"
    return {
        "message": f"保护完成：已注入抗源分离与抗转码主动防御扰动（SNR={snr:.1f} dB，耗时 {report['seconds']}s）",
        "artifacts": [
            {"kind": "audio", "label": "受保护音频", "filename": "protected.wav", "url": f"{base}/protected.wav"},
            {"kind": "image", "label": "波形与时频语谱对比图", "filename": "comparison.png", "url": f"{base}/comparison.png"},
            {"kind": "audio", "label": "保护扰动试听（×50 放大）", "filename": "delta.wav", "url": f"{base}/delta.wav"},
            {"kind": "json", "label": "量化处理报告", "filename": "report.json", "url": f"{base}/report.json"},
        ],
    }


@app.get("/files/{tok}/{name}")
def get_file(tok: str, name: str):
    if "/" in tok or "\\" in tok or ".." in tok or "/" in name or "\\" in name or ".." in name:
        return JSONResponse(status_code=400, content={"error": "非法文件路径"})
    p = FILES / tok / name
    if not p.is_file():
        return JSONResponse(status_code=404, content={"error": "文件不存在或已超过 24 小时清理期限"})
    return FileResponse(p)
