"""FastAPI 后端：三篇语音隐私保护论文（a001 / a009 / a090）+ L4 加分项（Enkidu-Plus / CS-Guard-Anon）交互演示平台。

启动：
  python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StarletteUploadFile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# 默认开启离线缓存并指向项目内可写目录，避免 Windows 无权写入系统默认缓存导致报错
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "checkpoints", "hf"))

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import Audio, load_audio, read_manifest, resample, save_audio  # noqa: E402
from src.core.metrics import SpeakerEmbedder, pesq_score, snr_db, stoi_score  # noqa: E402
from src.core.metrics import wer as wer_score  # noqa: E402
from src.core.runner import env_fingerprint  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402
from src.plugins.a090.adapter import A090Adapter  # noqa: E402

WORK = os.path.join(ROOT, "results", "web")
os.makedirs(WORK, exist_ok=True)

BONUS_DIR = os.path.join(ROOT, "results", "bonus")
DEMO_DIR = os.path.join(ROOT, "results", "demo_samples")
BASE_DIR = os.path.join(ROOT, "results", "baseline")
CASES_DIR = os.path.join(ROOT, "results", "cases")

# 标定后的 ECAPA 阈值（results/repro_final/a009/asv_thresholds_calibrated.json）
ECAPA_CALIBRATED_THRESHOLD = 0.3706
ECAPA_PAPER_THRESHOLD = 0.2922

ADAPTERS = {"a001": A001Adapter, "a009": A009Adapter, "a090": A090Adapter}

STATE: dict = {
    "adapters": {},
    "ready": {},       # True / False / "lazy"
    "errors": {},
    "fingerprints": {},
    "a009_ufps": {},   # {"paper": (r, i, path), "paper_plus": (r, i, path), ...}
    "ecapa": None,
    "t0": time.time(),
}
MODEL_LOCK = threading.Lock()
MAX_UPLOAD_MB = 30

ALLOWED_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".amr", ".webm"}


def _discover_a009_ufp(mode: str) -> str | None:
    """按优先级查找本地已训好的 a009 / Enkidu-Plus UFP 权重。"""
    ckpt_dir = Path(ROOT) / "checkpoints" / "a009"
    cache_dir = Path(CONFIG.cache) / "a009"
    patterns = {
        "paper_plus": ["*b3311420*paper_plus.npz", "*paper_plus.npz"],
        "paper_band_gate": ["*b3311420*paper_band_gate.npz", "*paper_band_gate.npz"],
        "paper_band": ["*b3311420*paper_band.npz", "*paper_band.npz"],
        "paper": ["*b3311420*paper.npz", "*_paper.npz", "ufp_s40_L120_n20.npz", "ufp_*.npz"],
    }.get(mode, ["ufp_*.npz"])
    for base in (ckpt_dir, cache_dir):
        if not base.exists():
            continue
        for pat in patterns:
            hits = sorted(base.glob(pat))
            if hits:
                return str(hits[0])
    return None


def _get_ecapa() -> SpeakerEmbedder | None:
    if STATE["ecapa"] is not None:
        return STATE["ecapa"]
    try:
        dev = CONFIG.resolve_device()
        emb = SpeakerEmbedder.get(device=dev, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
        STATE["ecapa"] = emb
        return emb
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["ecapa"] = f"{type(e).__name__}: {e}"
        return None


def _ecapa_sim(a: Audio, b: Audio) -> float | None:
    emb = _get_ecapa()
    if emb is None:
        return None
    try:
        a16, b16 = resample(a, 16000), resample(b, 16000)
        return float(emb.similarity(a16.wav, b16.wav))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ecapa similarity failed: {type(e).__name__}: {e}")
        return None


def _ensure_adapter_loaded(slug: str):
    """按需单例加载模型（a009_plus 复用 a009 适配器）。"""
    base_slug = "a009" if slug == "a009_plus" else slug
    if base_slug not in ADAPTERS:
        raise HTTPException(404, f"unknown model: {slug}; 可选 a009_plus, a009, a001, a090")
    if STATE["ready"].get(base_slug) is True and base_slug in STATE["adapters"]:
        return STATE["adapters"][base_slug]
    ad = STATE["adapters"].get(base_slug) or ADAPTERS[base_slug](CONFIG)
    try:
        ad.load()
        if base_slug == "a009":
            # 预载 Enkidu 原版与 Enkidu-Plus UFP
            import torch

            for mode in ("paper", "paper_plus"):
                p = _discover_a009_ufp(mode)
                if p:
                    d = np.load(p)
                    r = torch.from_numpy(d["real"]).float().to(ad.device)
                    i = torch.from_numpy(d["imag"]).float().to(ad.device)
                    STATE["a009_ufps"][mode] = (r, i, p)
            if "paper" in STATE["a009_ufps"]:
                ad.noise = STATE["a009_ufps"]["paper"][:2]
                ad.fit_meta = {"loaded_from": STATE["a009_ufps"]["paper"][2]}
                ad.warmup()
            elif ad.load_ufp():
                ad.warmup()
        STATE["adapters"][base_slug] = ad
        STATE["ready"][base_slug] = True
        STATE["errors"].pop(base_slug, None)
        return ad
    except Exception as e:  # noqa: BLE001
        STATE["ready"][base_slug] = False
        STATE["errors"][base_slug] = f"{type(e).__name__}: {e}"
        raise HTTPException(503, f"{slug} 加载失败: {type(e).__name__}: {e}") from e


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """快速非阻塞启动：优先预载极速实时模型 a009/Enkidu-Plus + ECAPA，重模型 a001/a090 按需懒加载。"""
    for slug in ADAPTERS:
        STATE["ready"][slug] = "lazy"
    try:
        _ensure_adapter_loaded("a009")
        _get_ecapa()
    except Exception as e:  # noqa: BLE001
        print(f"[warn] a009 preload failed: {e}")
    yield


app = FastAPI(title="主动语音隐私保护实验室 · a001 / a009 / a090", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "app", "frontend")), name="static")
app.mount("/files", StaticFiles(directory=WORK), name="files")
if os.path.isdir(BONUS_DIR):
    app.mount("/results-bonus", StaticFiles(directory=BONUS_DIR), name="results-bonus")
if os.path.isdir(DEMO_DIR):
    app.mount("/demo-samples", StaticFiles(directory=DEMO_DIR), name="demo-samples")


def _save_upload(f: UploadFile) -> tuple[str, Audio, str]:
    """原样保存上传文件并同步保存浏览器兼容的 16-bit WAV 预览副本。"""
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(f.filename or "in.wav")[1].lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"不支持的扩展名: {ext}（支持 {', '.join(sorted(ALLOWED_EXTS))}）")
    raw_path = os.path.join(WORK, f"{uid}{ext}")
    data = f.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"文件超过 {MAX_UPLOAD_MB} MB 限制")
    with open(raw_path, "wb") as out:
        out.write(data)
    try:
        audio = load_audio(raw_path, sr=None)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"无法解码音频（请确认文件完整或安装 ffmpeg）: {type(e).__name__}: {e}") from e
    # 生成统一的 WAV 供浏览器播放与 Canvas 波形/频谱分析（兼容 flac / opus / webm / m4a）
    orig_wav = os.path.join(WORK, f"{uid}_orig.wav")
    save_audio(orig_wav, audio)
    return uid, audio, orig_wav


def _metrics(clean: Audio, other: Audio, slug: str = "a001", adapter=None,
             ref_text: str | None = None, hyp_text: str | None = None,
             compute_sim: bool = False) -> dict:
    """SNR 在原生采样率；PESQ/STOI 统一 16 kHz（P.862 只支持 8/16 k）。

    a090 是**整段重合成**（波形与原音不对齐），SNR/PESQ/STOI 这些"波形相似度"
    指标没有意义 ⇒ 按 slug 分支，只报 ECAPA 余弦（隐私代理）与 WER（效用）。
    """
    def _f(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(f) else round(f, 4)

    if slug == "a090":
        sim = None
        if adapter is not None:
            try:
                sim = adapter.similarity(clean, other)
            except Exception as e:  # noqa: BLE001
                print(f"[metrics] a090 similarity failed: {type(e).__name__}: {e}")
        if sim is None and compute_sim:
            sim = _ecapa_sim(clean, other)
        w = wer_score(ref_text, hyp_text) if (ref_text and hyp_text) else None
        return {
            "snr_db": None,
            "pesq": None,
            "stoi": None,
            "secs_before_after": _f(sim),
            "asv_rejected": (sim < ECAPA_CALIBRATED_THRESHOLD) if sim is not None else None,
            "wer": _f(w),
            "note": "a090 重合成：波形不对齐，SNR/PESQ/STOI 无定义；只报 ECAPA 余弦与 WER",
        }

    c16, o16 = resample(clean, 16000), resample(other, 16000)
    out = {
        "snr_db": _f(snr_db(clean.wav, other.wav)),
        "pesq": _f(pesq_score(c16.wav, o16.wav, sr=16000, mode=CONFIG.pesq_mode)),
        "stoi": _f(stoi_score(c16.wav, o16.wav, sr=16000)),
    }
    if compute_sim:
        sim = _ecapa_sim(c16, o16)
        out["secs_before_after"] = _f(sim)
        out["asv_rejected"] = (sim < ECAPA_CALIBRATED_THRESHOLD) if sim is not None else None
    if ref_text and hyp_text:
        out["wer"] = _f(wer_score(ref_text, hyp_text))
    return out


def _fingerprint(slug: str, ad) -> str | None:
    if ad is None:
        return None
    if slug not in STATE["fingerprints"]:
        try:
            STATE["fingerprints"][slug] = ad.fingerprint()
        except Exception as e:  # noqa: BLE001
            STATE["errors"][f"{slug}:fingerprint"] = str(e)
            STATE["fingerprints"][slug] = None
    return STATE["fingerprints"][slug]


@app.get("/health")
def health():
    models = []
    for slug in ("a009_plus", "a009", "a001", "a090"):
        base = "a009" if slug == "a009_plus" else slug
        st = STATE["ready"].get(base, "lazy")
        ad = STATE["adapters"].get(base)
        models.append({
            "slug": slug,
            "fingerprint": _fingerprint(base, ad),
            "ready": st is True,
            "state": "ready" if st is True else ("lazy" if st == "lazy" else "error"),
            "error": STATE["errors"].get(base),
        })
    env = STATE.get("env")
    if env is None:
        env = env_fingerprint(ROOT)
        STATE["env"] = env
    dev = CONFIG.resolve_device()
    return {
        "status": "ok",
        "device": dev,
        "ecapa_ready": STATE["ecapa"] is not None,
        "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD,
        "models": models,
        "git_sha": env.get("git_sha"),
        "error": STATE["errors"] or None,
        "uptime_s": round(time.time() - STATE["t0"], 1),
    }


def _a009_ready(ad, align: str = "paper") -> bool:
    """加载对应模式的 UFP（paper 或 paper_plus）。"""
    if align in STATE["a009_ufps"]:
        r, i, p = STATE["a009_ufps"][align]
        ad.noise = (r, i)
        ad.fit_meta = {"loaded_from": p, "align": align}
        return True
    p = _discover_a009_ufp(align)
    if p:
        import torch

        d = np.load(p)
        r = torch.from_numpy(d["real"]).float().to(ad.device)
        i = torch.from_numpy(d["imag"]).float().to(ad.device)
        STATE["a009_ufps"][align] = (r, i, p)
        ad.noise = (r, i)
        ad.fit_meta = {"loaded_from": p, "align": align}
        return True
    if getattr(ad, "noise", None) is not None:
        return True
    if ad.load_ufp():
        return True
    try:
        rows = read_manifest(os.path.join(ROOT, "data", "manifests", "libritts_subset.jsonl"))
        audios = [load_audio(os.path.join(ROOT, r["path"]), sr=16000)
                  for r in rows[: CONFIG.enkidu_train_samples]]
        ad.fit(audios, tag="web_first_fit")
        return True
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["a009"] = f"fit failed: {e}"
        return False


@app.get("/api/models")
def models():
    dev = CONFIG.resolve_device()
    return [
        {
            "slug": "a009_plus",
            "name": "Enkidu-Plus (Ours · L4 主线)",
            "paper": "ACM MM 2025 + 本组改进",
            "paradigm": "频域共振峰掩码 + 语音能量包络门控 + EoT",
            "latency_hint": "~5 ms (CPU/GPU 极速实时 · 0 在线神经网络)",
            "sample_rate": 16000,
            "noise_level": CONFIG.enkidu_noise_level,
            "ufp_ready": "paper_plus" in STATE["a009_ufps"] or _discover_a009_ufp("paper_plus") is not None,
            "ready": STATE["ready"].get("a009") is True,
            "state": "ready" if STATE["ready"].get("a009") is True else str(STATE["ready"].get("a009", "lazy")),
            "device": dev,
        },
        {
            "slug": "a009",
            "name": "Enkidu 原版 (ACM MM 2025)",
            "paper": "ACM MM 2025",
            "paradigm": "全频带通用频域补丁 (UFP) 周期平铺",
            "latency_hint": "~4 ms (CPU/GPU 极速实时 · 适合与 Enkidu-Plus 对照)",
            "sample_rate": 16000,
            "noise_level": CONFIG.enkidu_noise_level,
            "ufp_ready": "paper" in STATE["a009_ufps"] or _discover_a009_ufp("paper") is not None,
            "ready": STATE["ready"].get("a009") is True,
            "state": "ready" if STATE["ready"].get("a009") is True else str(STATE["ready"].get("a009", "lazy")),
            "device": dev,
        },
        {
            "slug": "a001",
            "name": "E2E-VGuard (NeurIPS 2025)",
            "paper": "NeurIPS 2025",
            "paradigm": "逐条波形 PGD 对抗微扰（6 编码器 + Wav2Vec2 + 心理声学）",
            "latency_hint": "GPU ~15-30s (50-100步) / 论文 500步 ~2.5min",
            "sample_rate": 24000,
            "epochs": CONFIG.epochs,
            "epsilon": CONFIG.epsilon(),
            "ready": STATE["ready"].get("a001") is True,
            "state": "ready" if STATE["ready"].get("a001") is True else str(STATE["ready"].get("a001", "lazy")),
            "device": dev,
        },
        {
            "slug": "a090",
            "name": "CS Voice Anonymization (Interspeech 2025)",
            "paper": "Interspeech 2025 + CS-Guard-Anon (L4 辅线)",
            "paradigm": "Whisper ASR → GAN 伪声纹 → ToucanTTS 多语混说重合成",
            "latency_hint": "GPU ~3-8s / CPU ~15-30s（彻底替换音色，天然抗压缩）",
            "sample_rate": 16000,
            "ready": STATE["ready"].get("a090") is True,
            "state": "ready" if STATE["ready"].get("a090") is True else str(STATE["ready"].get("a090", "lazy")),
            "device": dev,
        },
    ]


@app.get("/api/attacks")
def attacks():
    return atk.list_attacks()


@app.get("/api/presets")
def presets():
    """内置一键试听与测试样音（无需用户到处找文件即可体验完整上传/保护/攻击链路）。"""
    candidates = [
        {
            "id": "en_librispeech",
            "title": "英文清晰人声（LibriSpeech 4446）",
            "lang": "EN · 16 kHz",
            "desc": "a009 & Enkidu-Plus 金标准对比样本，适合体验 Opus 压缩与谱减降噪剪刀差",
            "rel": "results/bonus/l1_failure_cases/case1_2_enkidu_vs_plus/01_original.wav",
            "url": "/results-bonus/l1_failure_cases/case1_2_enkidu_vs_plus/01_original.wav",
        },
        {
            "id": "en_libritts_a001",
            "title": "英文高清样音（LibriTTS 5339 · a001 标准）",
            "lang": "EN · 24 kHz",
            "desc": "a001 E2E-VGuard 论文官方对齐样本，适合体验心理声学掩蔽与 Wav2Vec2 改写",
            "rel": "results/demo_samples/a001/sample1_libritts5339/01_original.wav",
            "url": "/demo-samples/a001/sample1_libritts5339/01_original.wav",
        },
        {
            "id": "cs_zh_en",
            "title": "中英自然混说（CS-Dialogue <MIX>）",
            "lang": "ZH-EN CS",
            "desc": "含 hiking/camping/activity 等 24 个语码切换点，适合体验 a090 与 CS-Guard-Anon",
            "rel": "results/bonus/l1_failure_cases/case3_cs_guard_a090/01_original.wav",
            "url": "/results-bonus/l1_failure_cases/case3_cs_guard_a090/01_original.wav",
        },
        {
            "id": "cs_en_es",
            "title": "西英自然混说（Bangor MIAMI CS）",
            "lang": "EN-ES CS",
            "desc": "a090 Table 3A 双语真实对话样本，体验多语重合成匿名",
            "rel": "results/demo_samples/a090/miami_cs_ABI_zeledon06_1003285-1006605_orig.wav",
            "url": "/demo-samples/a090/miami_cs_ABI_zeledon06_1003285-1006605_orig.wav",
        },
        {
            "id": "cs_zh_en_2",
            "title": "中英混说样音 #2（CS-Dialogue U0017）",
            "lang": "ZH-EN CS",
            "desc": "短句中英切换样本，响应更快",
            "rel": "results/demo_samples/a090/csdialogue_cs_ZH-CN_U0017_S0_109_orig.wav",
            "url": "/demo-samples/a090/csdialogue_cs_ZH-CN_U0017_S0_109_orig.wav",
        },
    ]
    return [c for c in candidates if os.path.exists(os.path.join(ROOT, c["rel"]))]


def _read_json_safe(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


@app.get("/api/results/summary")
def results_summary():
    """读取全部冻结基线与加分项 JSON，供数据看板与加分项展厅实时渲染。"""
    return {
        "a001": _read_json_safe(os.path.join(BASE_DIR, "a001_v2.json")),
        "a009": _read_json_safe(os.path.join(BASE_DIR, "a009.json")),
        "a090": _read_json_safe(os.path.join(BASE_DIR, "a090.json")),
        "efficiency": _read_json_safe(os.path.join(BONUS_DIR, "cross_efficiency_table.json")) or _read_json_safe(os.path.join(CASES_DIR, "cross_efficiency_table.json")),
        "bonus_matrix": _read_json_safe(os.path.join(BONUS_DIR, "l2_cross_channel_matrix.json")),
        "bonus_enkidu_plus": _read_json_safe(os.path.join(BONUS_DIR, "l4_enkidu_plus_ablation.json")),
        "bonus_cs_guard": _read_json_safe(os.path.join(BONUS_DIR, "l4_a090_cs_guard.json")),
        "bonus_coldstart": _read_json_safe(os.path.join(BONUS_DIR, "l2_coldstart_a009.json")),
        "bonus_cross_asr": _read_json_safe(os.path.join(BONUS_DIR, "l2_cross_asr_a001.json")),
        "case1_2": _read_json_safe(os.path.join(BONUS_DIR, "l1_failure_cases", "case1_2_enkidu_vs_plus", "case_card.json")),
        "case3": _read_json_safe(os.path.join(BONUS_DIR, "l1_failure_cases", "case3_cs_guard_a090", "case_card.json")),
        "case4": _read_json_safe(os.path.join(BONUS_DIR, "l1_failure_cases", "case4_cross_asr_a001.json")),
    }


def _protect_single(
    uid: str,
    native: Audio,
    slug: str,
    timbre_mode: str = "untargeted",
    epochs: int = 0,
    chunk: float = -1.0,
    noise_level: float = -1.0,
    cs_enhance: bool = False,
    run_asr: bool = False,
    out_suffix: str = "protected",
) -> dict:
    t0 = time.perf_counter()
    a = _ensure_adapter_loaded(slug)
    audio = resample(native, a.sample_rate)

    with MODEL_LOCK:
        if slug in ("a009", "a009_plus"):
            align = "paper_plus" if slug == "a009_plus" else "paper"
            if not _a009_ready(a, align=align):
                raise HTTPException(503, f"{slug} UFP 尚未就绪")
            prev_align = getattr(a.cfg, "enkidu_align", "upstream")
            a.cfg.enkidu_align = align
            try:
                kw = {} if noise_level < 0 else {"noise_level": noise_level}
                adv, meta = a.protect(audio, tag=f"web_{uid}", **kw)
            finally:
                a.cfg.enkidu_align = prev_align
        elif slug == "a090":
            prev_env = os.environ.get("A090_CS_ENHANCE")
            os.environ["A090_CS_ENHANCE"] = "1" if cs_enhance else "0"
            try:
                adv, meta = a.protect(audio, tag=f"web_{uid}")
            finally:
                if prev_env is None:
                    os.environ.pop("A090_CS_ENHANCE", None)
                else:
                    os.environ["A090_CS_ENHANCE"] = prev_env
        else:
            prev_epochs = CONFIG.epochs
            if epochs and epochs > 0 and epochs != CONFIG.epochs:
                CONFIG.epochs = epochs
            try:
                adv, meta = a.protect_long(
                    audio,
                    chunk_s=(None if chunk < 0 else chunk),
                    timbre_mode=timbre_mode,
                    tag=f"web_{uid}",
                )
            finally:
                CONFIG.epochs = prev_epochs

        prot_name = f"{uid}_{out_suffix}.wav"
        save_audio(os.path.join(WORK, prot_name), adv)

        tr = None
        if slug == "a090":
            ref = (meta.get("text") or "").strip()
            hyp = a.transcribe(adv).strip() if run_asr else ""
            m = _metrics(audio, adv, slug=slug, adapter=a, ref_text=ref, hyp_text=hyp, compute_sim=True)
            m["elapsed_s"] = round(float(meta.get("elapsed_s", 0.0)), 4)
            tr = {"before": ref, "after": hyp or "（未勾选二次 ASR 复核）"}
        else:
            ref, hyp = None, None
            if run_asr or slug == "a001":
                try:
                    engine = "target" if slug == "a001" else "whisper"
                    ref = a.transcribe(audio, engine=engine).strip()
                    hyp = a.transcribe(adv, engine=engine).strip()
                    tr = {"before": ref, "after": hyp}
                except Exception as e:  # noqa: BLE001
                    tr = {"error": f"{type(e).__name__}: {e}"}
            m = _metrics(audio, adv, slug=slug, adapter=a, ref_text=ref, hyp_text=hyp, compute_sim=True)
            m["elapsed_s"] = round(float(meta.get("elapsed_s", 0.0)), 4)

    elapsed = time.perf_counter() - t0
    res = {
        "id": uid,
        "slug": slug,
        "align": meta.get("align"),
        "cs_enhance": cs_enhance if slug == "a090" else None,
        "fingerprint": _fingerprint("a009" if slug == "a009_plus" else slug, a),
        "original_url": f"/files/{uid}_orig.wav",
        "protected_url": f"/files/{prot_name}",
        "metrics": m,
        "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD,
        "elapsed_ms": round(elapsed * 1000, 1),
        "rtf": round(float(meta.get("elapsed_s", 0.0)) / max(audio.duration, 1e-6), 5),
        "duration_s": round(audio.duration, 2),
        "sample_rate": audio.sr,
        "timbre_mode": timbre_mode,
        "noise_level": meta.get("noise_level"),
        "target_text": meta.get("target_text") or (meta.get("text") if slug == "a090" else None),
        "rtc": round(float(meta["rtc"]), 6) if meta.get("rtc") is not None else None,
        "full_coverage": meta.get("full_coverage"),
    }
    if tr is not None:
        res["transcript"] = tr
    return res


@app.post("/api/protect")
async def protect(
    file: UploadFile = File(...),
    slug: str = Form("a009_plus"),
    timbre_mode: str = Form("untargeted"),
    epochs: int = Form(0),
    chunk: float = Form(-1.0),
    noise_level: float = Form(-1.0),
    cs_enhance: bool = Form(False),
    run_asr: bool = Form(False),
):
    uid, native, _ = _save_upload(file)
    res = await run_in_threadpool(
        _protect_single, uid, native, slug, timbre_mode, epochs, chunk, noise_level, cs_enhance, run_asr
    )
    return JSONResponse(res)


_METHOD_ID_ALIASES: dict[str, tuple[str, dict]] = {
    "a001": ("a001", {}),
    "e2e-vguard": ("a001", {}),
    "e2e_vguard": ("a001", {}),
    "vguard": ("a001", {}),
    "a009": ("a009", {}),
    "enkidu": ("a009", {}),
    "a009_plus": ("a009_plus", {}),
    "a009-plus": ("a009_plus", {}),
    "enkidu-plus": ("a009_plus", {}),
    "enkidu_plus": ("a009_plus", {}),
    "a090": ("a090", {}),
    "ganmulti": ("a090", {}),
    "cs-anon": ("a090", {}),
    "cs_anon": ("a090", {}),
    "a090_cs_guard": ("a090", {"cs_enhance": True}),
    "a090-cs-guard": ("a090", {"cs_enhance": True}),
    "cs-guard-anon": ("a090", {"cs_enhance": True}),
    "cs_guard_anon": ("a090", {"cs_enhance": True}),
}


def _resolve_method_id(method_id: str) -> tuple[str, dict]:
    key = (method_id or "a009_plus").strip().lower()
    if key in _METHOD_ID_ALIASES:
        slug, defaults = _METHOD_ID_ALIASES[key]
        return slug, dict(defaults)
    # 兼容官方提交指南推荐的带组号 ID（如 group_12_e2e_vguard / group_12_enkidu_plus / group_12_cs_guard_anon）
    norm = key.replace("-", "_")
    if "a009_plus" in norm or "enkidu_plus" in norm:
        return "a009_plus", {}
    if "cs_guard" in norm:
        return "a090", {"cs_enhance": True}
    if "a001" in norm or "vguard" in norm:
        return "a001", {}
    if "a009" in norm or "enkidu" in norm:
        return "a009", {}
    if "a090" in norm or "ganmulti" in norm or "cs_anon" in norm or "voice_anon" in norm:
        return "a090", {}
    raise HTTPException(
        400,
        f"不支持的 method_id: {method_id}（可选: a001/e2e_vguard, a009/enkidu, a009_plus/enkidu_plus, a090/ganmulti, cs_guard_anon，支持 group_XX_ 前缀）",
    )


def _public_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto")
    host = request.headers.get("x-forwarded-host")
    if proto and host:
        return f"{proto.split(',')[0].strip()}://{host.split(',')[0].strip()}"
    return str(request.base_url).rstrip("/")


def _as_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(val, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError) as e:
        raise HTTPException(400, f"非法整数参数值: {val}") from e


def _as_float(val, default: float = -1.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError) as e:
        raise HTTPException(400, f"非法浮点参数值: {val}") from e


@app.post("/api/process")
@app.post("/process")
async def official_process(request: Request):
    """课程官方前端平台 (lym-lab/algorithm_research_frontend) 统一兼容接口。

    严格对齐 docs/算法接入规范.md 与 src/services/algorithms.js：
    - 入参（multipart/form-data）：素材文件字段 + method_id + parameters(JSON 字符串)
    - 成功响应（HTTP 200）：{"message": "...", "artifacts": [{"kind", "label", "filename", "url"}]}
      其中 url 使用相对路径 /files/...，由官方前端 safeUrl(url, endpoint) 按接口地址自动解析协议与域名。
    - 失败响应（4xx/5xx）：{"error": "用户可理解的错误说明", "detail": "..."}
    """
    try:
        return await _official_process_impl(request)
    except HTTPException as e:
        msg = str(e.detail)
        return JSONResponse({"error": msg, "detail": msg}, status_code=e.status_code)
    except Exception as e:  # noqa: BLE001
        msg = f"算法处理失败: {type(e).__name__}: {e}"
        return JSONResponse({"error": msg, "detail": msg}, status_code=500)


async def _official_process_impl(request: Request):
    form = await request.form()
    raw_method = str(form.get("method_id") or form.get("method") or form.get("slug") or "a009_plus")
    slug, defaults = _resolve_method_id(raw_method)

    params: dict = dict(defaults)
    raw_params = form.get("parameters")
    if raw_params is not None and str(raw_params).strip():
        try:
            parsed = json.loads(str(raw_params))
        except json.JSONDecodeError as e:
            raise HTTPException(400, f"parameters 不是合法 JSON 字符串: {e}") from e
        if not isinstance(parsed, dict):
            raise HTTPException(400, "parameters 必须是 JSON 对象")
        params.update(parsed)

    # 兼容直接平铺在 form-data 中的同名参数
    reserved = {"method_id", "method", "slug", "parameters"}
    upload: UploadFile | None = None
    preferred_file_keys = ("audio", "file", "input", "input_audio", "audio_file")
    for k in preferred_file_keys:
        v = form.get(k)
        if isinstance(v, (UploadFile, StarletteUploadFile)):
            upload = v
            break
    for k, v in form.multi_items():
        if isinstance(v, (UploadFile, StarletteUploadFile)):
            if upload is None:
                upload = v
            continue
        if k not in reserved and k not in params and str(v).strip() != "":
            params[k] = v

    if upload is None:
        raise HTTPException(400, "缺少上传音频文件（请通过 audio / file 字段提交音频）")

    uid, native, _ = _save_upload(upload)
    timbre_mode = str(params.get("timbre_mode", "untargeted"))
    raw_epochs = params.get("epochs")
    if slug == "a001":
        # 官方前端同步等待单次 HTTP 响应：默认 30 步兼顾效果与响应时长，显式传参允许 10–500 步
        epochs = 30 if (raw_epochs is None or raw_epochs == "") else _as_int(raw_epochs, 30)
        if epochs < 10 or epochs > 500:
            raise HTTPException(400, f"a001 迭代步数 epochs 须在 10–500 之间（收到 {epochs}）")
    else:
        epochs = _as_int(raw_epochs, 0)
    chunk = _as_float(params.get("chunk"), -1.0)
    noise_level = _as_float(params.get("noise_level"), -1.0)
    cs_enhance = _as_bool(params.get("cs_enhance"), defaults.get("cs_enhance", False))
    run_asr = _as_bool(params.get("run_asr"), False)
    attack_kind = str(params.get("attack", "") or "").strip()

    def _work():
        res = _protect_single(
            uid,
            native,
            slug,
            timbre_mode=timbre_mode,
            epochs=epochs,
            chunk=chunk,
            noise_level=noise_level,
            cs_enhance=cs_enhance,
            run_asr=run_asr,
        )
        attack_info = None
        if attack_kind and attack_kind.lower() != "none":
            prot_path = os.path.join(WORK, os.path.basename(res["protected_url"]))
            prot_audio = load_audio(prot_path, sr=None)
            try:
                atk_audio = atk.apply_attack(prot_audio, attack_kind)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"无效信道攻击参数 attack={attack_kind}: {e}") from e
            atk_fname = f"{uid}_attacked_{attack_kind}.wav"
            save_audio(os.path.join(WORK, atk_fname), atk_audio)
            orig16 = resample(native, 16000)
            sim_after = _ecapa_sim(orig16, resample(atk_audio, 16000))
            attack_info = {
                "kind": attack_kind,
                "filename": atk_fname,
                "url": f"/files/{atk_fname}",
                "secs_after": round(sim_after, 4) if sim_after is not None else None,
                "asv_rejected": (sim_after < ECAPA_CALIBRATED_THRESHOLD) if sim_after is not None else None,
            }
        return res, attack_info

    res, attack_info = await run_in_threadpool(_work)

    prot_fname = os.path.basename(res["protected_url"])
    orig_fname = os.path.basename(res["original_url"])
    report_fname = f"{uid}_report.json"

    # 使用相对路径 /files/...，官方前端 safeUrl(url, endpoint) 会按接口 URL 的协议与域名自动解析
    artifacts = [
        {
            "kind": "audio",
            "label": "隐私保护音频 (Protected)",
            "filename": prot_fname,
            "url": res["protected_url"],
            "mime_type": "audio/wav",
        },
    ]
    if attack_info is not None:
        artifacts.append({
            "kind": "audio",
            "label": f"经 {attack_info['kind']} 信道测试后音频",
            "filename": attack_info["filename"],
            "url": attack_info["url"],
            "mime_type": "audio/wav",
        })
    artifacts.extend([
        {
            "kind": "audio",
            "label": "原始输入音频 (Original)",
            "filename": orig_fname,
            "url": res["original_url"],
            "mime_type": "audio/wav",
        },
        {
            "kind": "json",
            "label": "评测指标报告 (Metrics JSON)",
            "filename": report_fname,
            "url": f"/files/{report_fname}",
            "mime_type": "application/json",
        },
    ])

    m = res.get("metrics") or {}
    parts = [f"模型 {slug} 处理完成（耗时 {res['elapsed_ms']} ms）"]
    if m.get("secs_before_after") is not None:
        verdict = "已拦截声纹识别" if m.get("asv_rejected") else "高于声纹阈值"
        parts.append(f"ECAPA 相似度 {m['secs_before_after']}（阈值 {ECAPA_CALIBRATED_THRESHOLD}，{verdict}）")
    if m.get("snr_db") is not None:
        parts.append(f"SNR {m['snr_db']} dB")
    if m.get("stoi") is not None:
        parts.append(f"STOI {m['stoi']}")
    if attack_info is not None and attack_info.get("secs_after") is not None:
        atk_verdict = "保护存活" if attack_info.get("asv_rejected") else "保护衰减"
        parts.append(f"经 {attack_info['kind']} 后 ECAPA {attack_info['secs_after']}（{atk_verdict}）")
    message = "；".join(parts)

    payload = {
        "status": "ok",
        "id": uid,
        "method_id": raw_method,
        "slug": slug,
        "message": message,
        "metrics": m,
        "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD,
        "elapsed_ms": res["elapsed_ms"],
        "duration_s": res["duration_s"],
        "sample_rate": res["sample_rate"],
        "artifacts": artifacts,
    }
    if res.get("transcript") is not None:
        payload["transcript"] = res["transcript"]
    if attack_info is not None:
        payload["attack"] = attack_info

    with open(os.path.join(WORK, report_fname), "w", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, indent=2)

    return JSONResponse(payload)


@app.post("/api/compare_enkidu")
async def compare_enkidu(
    file: UploadFile = File(...),
    noise_level: float = Form(0.4),
):
    """一键在用户上传的同一条本地音频上，对比 Enkidu 原版 (M0) vs Enkidu-Plus (M3) 在 4 种真实信道下的表现。"""
    uid, native, _ = _save_upload(file)

    def _work():
        r_m0 = _protect_single(uid, native, "a009", noise_level=noise_level, run_asr=False, out_suffix="m0")
        r_m3 = _protect_single(uid, native, "a009_plus", noise_level=noise_level, run_asr=False, out_suffix="m3")
        orig16 = resample(native, 16000)
        p_m0 = load_audio(os.path.join(WORK, f"{uid}_m0.wav"), sr=16000)
        p_m3 = load_audio(os.path.join(WORK, f"{uid}_m3.wav"), sr=16000)
        channels = ["none", "opus_16", "opus_8", "resample_8k", "sg_denoise"]
        rows = []
        for ch in channels:
            a0 = p_m0 if ch == "none" else atk.apply_attack(p_m0, ch)
            a3 = p_m3 if ch == "none" else atk.apply_attack(p_m3, ch)
            s0 = _ecapa_sim(orig16, a0)
            s3 = _ecapa_sim(orig16, a3)
            rows.append({
                "channel": ch,
                "m0_secs": round(s0, 4) if s0 is not None else None,
                "m0_rejected": (s0 < ECAPA_CALIBRATED_THRESHOLD) if s0 is not None else None,
                "m3_secs": round(s3, 4) if s3 is not None else None,
                "m3_rejected": (s3 < ECAPA_CALIBRATED_THRESHOLD) if s3 is not None else None,
            })
        return {
            "id": uid,
            "original_url": f"/files/{uid}_orig.wav",
            "m0": r_m0,
            "m3": r_m3,
            "channels": rows,
            "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD,
        }

    return JSONResponse(await run_in_threadpool(_work))


@app.post("/api/attack")
async def attack(
    file: UploadFile = File(...),
    kind: str = Form("mp3_128"),
    orig_id: str = Form(""),
):
    uid, audio, _ = _save_upload(file)

    def _work():
        try:
            out = atk.apply_attack(audio, kind)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"{type(e).__name__}: {e}") from e
        path = os.path.join(WORK, f"{uid}_{kind}.wav")
        save_audio(path, out)
        res = {
            "url": f"/files/{os.path.basename(path)}",
            "kind": kind,
            "duration_s": round(out.duration, 2),
            "sample_rate": out.sr,
            "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD,
        }
        # 若提供了原始音频 ID，同时实时计算攻击后的声纹相似度与保护存活判定
        if orig_id:
            orig_p = os.path.join(WORK, f"{orig_id}_orig.wav")
            if os.path.exists(orig_p):
                orig_audio = load_audio(orig_p, sr=16000)
                sim_after = _ecapa_sim(orig_audio, out)
                sim_before = _ecapa_sim(orig_audio, audio)
                res["secs_after"] = round(sim_after, 4) if sim_after is not None else None
                res["secs_before"] = round(sim_before, 4) if sim_before is not None else None
                res["delta_secs"] = round(sim_after - sim_before, 4) if (sim_after is not None and sim_before is not None) else None
                res["asv_rejected"] = (sim_after < ECAPA_CALIBRATED_THRESHOLD) if sim_after is not None else None
        return res

    return await run_in_threadpool(_work)


@app.post("/api/attack/batch")
async def attack_batch(
    orig_id: str = Form(...),
    protected_file: str = Form(...),
    kinds: str = Form("none,opus_16,opus_8,resample_8k,sg_denoise"),
):
    """对用户已保护好的音频一键施加多信道压测，返回每个信道后的 ECAPA SECS 与音频直链。"""
    orig_p = os.path.join(WORK, f"{os.path.basename(orig_id)}_orig.wav")
    prot_p = os.path.join(WORK, os.path.basename(protected_file))
    if not os.path.exists(orig_p) or not os.path.exists(prot_p):
        raise HTTPException(404, "未找到原始或受保护音频，请先完成第 ① 步保护")
    kind_list = [k.strip() for k in kinds.split(",") if k.strip()]

    def _work():
        orig_a = load_audio(orig_p, sr=16000)
        prot_a = load_audio(prot_p, sr=16000)
        rows = []
        for k in kind_list:
            try:
                out = prot_a if k == "none" else atk.apply_attack(prot_a, k)
                fname = f"{os.path.basename(orig_id)}_batch_{k}.wav"
                save_audio(os.path.join(WORK, fname), out)
                sim = _ecapa_sim(orig_a, out)
                rows.append({
                    "kind": k,
                    "url": f"/files/{fname}",
                    "secs": round(sim, 4) if sim is not None else None,
                    "asv_rejected": (sim < ECAPA_CALIBRATED_THRESHOLD) if sim is not None else None,
                })
            except Exception as e:  # noqa: BLE001
                rows.append({"kind": k, "error": f"{type(e).__name__}: {e}"})
        return {"rows": rows, "ecapa_threshold": ECAPA_CALIBRATED_THRESHOLD}

    return await run_in_threadpool(_work)


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), engine: str = Form("target"), slug: str = Form("a001")):
    base_slug = "a009" if slug == "a009_plus" else slug
    a = _ensure_adapter_loaded(base_slug)
    _, native, _ = _save_upload(file)
    audio = resample(native, a.sample_rate)
    eng = "whisper" if base_slug == "a009" else engine
    text = await run_in_threadpool(lambda: a.transcribe(audio, engine=eng) if base_slug != "a090" else a.transcribe(audio))
    return {"engine": eng, "slug": slug, "text": text.strip()}


@app.post("/api/metrics")
async def metrics(clean: UploadFile = File(...), watermarked: UploadFile = File(...), slug: str = Form("a001")):
    a = _ensure_adapter_loaded(slug)
    _, a1, _ = _save_upload(clean)
    _, a2, _ = _save_upload(watermarked)
    a1, a2 = resample(a1, a.sample_rate), resample(a2, a.sample_rate)
    if slug == "a090":
        def _m090():
            ref = a.transcribe(a1).strip()
            hyp = a.transcribe(a2).strip()
            return _metrics(a1, a2, slug=slug, adapter=a, ref_text=ref, hyp_text=hyp, compute_sim=True)

        return await run_in_threadpool(_m090)
    return await run_in_threadpool(lambda: _metrics(a1, a2, slug=slug, compute_sim=True))


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "app", "frontend", "index.html"))
