"""
FastAPI Backend strictly aligned with lym-lab/algorithm_research_frontend HTTP contract.

Endpoint:
  POST /process (multipart/form-data)
    - protected_audio: uploaded audio file (required)
    - target_audio: uploaded target reference audio y (optional; falls back to built-in sample)
    - content_audio: uploaded content audio u (optional; falls back to built-in sample)
    - method_id: str
    - parameters: JSON string

Response (HTTP 200 JSON):
  {
    "message": "...",
    "artifacts": [
      {"kind": "audio"|"image"|"json"|"text", "label": "...", "filename": "...", "url": "/files/<job_id>/..."}
    ]
  }
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import librosa
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.core.recoverable_ae import run_attack, run_recovery
from src.eval.metrics import evaluate_audio_quality
from src.eval.visualize import plot_mel_and_perturbation, plot_optimization_curves
from src.models.adain_vc import AdaInVCWrapper
from src.models.speaker_verifier import DVectorVerifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ROOT = Path(os.environ.get("CHECKPOINT_ROOT", str(PROJECT_ROOT / "checkpoints")))
ADAIN_DIR = str(CHECKPOINT_ROOT / "adain_vc")
DVEC_DIR = str(CHECKPOINT_ROOT / "dvector")
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "default_samples"
JOBS_DIR = PROJECT_ROOT / "runtime_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))
SV_THRESHOLD = float(os.environ.get("SV_THRESHOLD", "0.657"))

app = FastAPI(title="Recoverable Audio Adversarial Protection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(JOBS_DIR)), name="files")

_vc: Optional[AdaInVCWrapper] = None
_sv: Optional[DVectorVerifier] = None


def get_models() -> tuple[AdaInVCWrapper, DVectorVerifier]:
    global _vc, _sv
    if _vc is None:
        _vc = AdaInVCWrapper(ADAIN_DIR)
    if _sv is None:
        _sv = DVectorVerifier(DVEC_DIR, device=_vc.device)
    return _vc, _sv


def cleanup_old_jobs() -> None:
    now = time.time()
    for p in JOBS_DIR.iterdir():
        if p.is_dir():
            try:
                if now - p.stat().st_mtime > JOB_TTL_SECONDS:
                    shutil.rmtree(p, ignore_errors=True)
            except Exception:
                pass


def _save_upload(upload: UploadFile, dst: Path, max_mb: float = 25.0) -> Path:
    data = upload.file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail=f"涓婁紶鏂囦欢 {upload.filename} 涓虹┖")
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"鏂囦欢瓒呰繃 {max_mb} MB 闄愬埗")
    dst.write_bytes(data)
    return dst


def _resolve_default_sample(name: str) -> str:
    candidate = DEFAULT_SAMPLES_DIR / name
    if not candidate.exists():
        raise HTTPException(status_code=500, detail=f"缂哄皯鏈嶅姟绔粯璁ゅ弬鑰冮煶棰? {name}锛岃涓婁紶瀵瑰簲闊抽鏂囦欢")
    return str(candidate)


def _select_farthest_target(vc: AdaInVCWrapper, x_mel) -> tuple[str, str, float]:
    """Automatically pick the reference speaker y in default_samples/targets/
    that is farthest from x in AdaIN-VC speaker embedding space (avoiding same-gender collapse)."""
    import torch
    import torch.nn.functional as F

    targets_dir = DEFAULT_SAMPLES_DIR / "targets"
    candidates = sorted(targets_dir.glob("*.wav")) if targets_dir.exists() else []
    if not candidates:
        fallback = _resolve_default_sample("default_target_y.wav")
        return fallback, os.path.basename(fallback), 0.0

    with torch.no_grad():
        emb_x = vc.model.speaker_encoder(x_mel)
        best_path = str(candidates[0])
        best_name = candidates[0].name
        best_sim = 2.0
        for p in candidates:
            y_m = vc.file_to_mel_tensor(str(p))
            emb_y = vc.model.speaker_encoder(y_m)
            sim = float(F.cosine_similarity(emb_x, emb_y, dim=1).mean().item())
            if sim < best_sim:
                best_sim = sim
                best_path = str(p)
                best_name = p.name
    return best_path, best_name, round(best_sim, 4)


@app.get("/health")
def health() -> Dict[str, Any]:
    vc, _ = get_models()
    return {
        "status": "ok",
        "device": vc.device,
        "sample_rate": vc.sample_rate,
        "sv_threshold": SV_THRESHOLD,
    }


@app.post("/process")
async def process_audio(
    method_id: str = Form("recoverable_vc_defense"),
    parameters: str = Form("{}"),
    protected_audio: UploadFile = File(...),
    target_audio: Optional[UploadFile] = File(None),
    content_audio: Optional[UploadFile] = File(None),
):
    cleanup_old_jobs()

    try:
        params: Dict[str, Any] = json.loads(parameters) if parameters else {}
    except json.JSONDecodeError as e:
        return JSONResponse(status_code=400, content={"error": f"parameters 涓嶆槸鍚堟硶 JSON: {e}"})

    mode = str(params.get("mode", "full_pipeline"))
    approach = str(params.get("approach", "emb"))
    if approach not in ("emb", "e2e", "fb"):
        return JSONResponse(status_code=400, content={"error": f"涓嶆敮鎸佺殑浼樺寲鏂瑰紡 approach={approach}"})

    try:
        eps = float(params.get("eps", 0.35))
        lam = float(params.get("lam", 0.5))
        lr = float(params.get("lr", 0.001))
        n_iters = int(params.get("n_iters", 600))
        robust_eot = bool(params.get("robust_eot", False))
        band_aware = bool(params.get("band_aware", False))
    except (ValueError, TypeError) as e:
        return JSONResponse(status_code=400, content={"error": f"鍙傛暟鏁板€艰В鏋愬け璐? {e}"})

    if not (0.01 <= eps <= 0.8):
        return JSONResponse(status_code=400, content={"error": "eps 搴斿湪 [0.01, 0.8] 鑼冨洿鍐?})
    if not (20 <= n_iters <= 2000):
        return JSONResponse(status_code=400, content={"error": "n_iters 搴斿湪 [20, 2000] 鑼冨洿鍐?})

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    try:
        vc, sv = get_models()
        x_ext = Path(protected_audio.filename or "x.wav").suffix or ".wav"
        x_path = str(_save_upload(protected_audio, job_dir / f"input_x{x_ext}"))

        x_raw, _ = librosa.load(x_path, sr=vc.sample_rate, mono=True)
        if len(x_raw) < int(0.3 * vc.sample_rate):
            return JSONResponse(status_code=400, content={"error": "杈撳叆闊抽杩囩煭锛堥渶鑷冲皯 0.3 绉掞級"})
        if len(x_raw) > int(20.0 * vc.sample_rate):
            x_raw = x_raw[: int(20.0 * vc.sample_rate)]
            sf.write(x_path, x_raw, vc.sample_rate)

        x_mel = vc.file_to_mel_tensor(x_path)

        auto_target_info: Dict[str, Any] = {}
        if target_audio is not None and target_audio.filename:
            y_ext = Path(target_audio.filename).suffix or ".wav"
            y_path = str(_save_upload(target_audio, job_dir / f"input_y{y_ext}"))
            auto_target_info = {"source": "uploaded", "name": target_audio.filename}
        else:
            y_path, y_name, sim_xy = _select_farthest_target(vc, x_mel)
            auto_target_info = {"source": "auto_farthest", "name": y_name, "es_cos_sim_to_x": sim_xy}

        if content_audio is not None and content_audio.filename:
            u_ext = Path(content_audio.filename).suffix or ".wav"
            u_path = str(_save_upload(content_audio, job_dir / f"input_u{u_ext}"))
        else:
            u_path = _resolve_default_sample("default_content_u.wav")

        y_mel = vc.file_to_mel_tensor(y_path)
        u_mel = vc.file_to_mel_tensor(u_path)
        x_raw_trim, _ = librosa.effects.trim(x_raw, top_db=vc.preprocess_cfg["top_db"])

        artifacts: List[Dict[str, str]] = []
        report: Dict[str, Any] = {
            "method_id": method_id,
            "mode": mode,
            "approach": approach,
            "target_speaker": auto_target_info,
            "parameters": {
                "eps": eps,
                "lam": lam,
                "lr": lr,
                "n_iters": n_iters,
                "robust_eot": robust_eot,
                "band_aware": band_aware,
            },
            "device": vc.device,
            "sv_threshold": SV_THRESHOLD,
        }

        if mode == "recover_only":
            # Treat uploaded protected_audio as already-protected audio x+delta
            rec_res = run_recovery(
                vc.model, x_mel, y_mel, u_mel=u_mel,
                approach=approach, eps=eps, lam=lam, lr=lr, n_iters=n_iters,
                robust_eot=robust_eot, band_aware=band_aware,
            )
            rec_path = str(job_dir / "recovered.wav")
            vc.save_mel_as_wav(rec_res.output_mel, rec_path)

            vc_in_path = str(job_dir / "vc_input.wav")
            vc_rec_path = str(job_dir / "vc_recovered.wav")
            vc.save_mel_as_wav(vc.convert_mels(u_mel, x_mel), vc_in_path)
            vc.save_mel_as_wav(vc.convert_mels(u_mel, rec_res.output_mel), vc_rec_path)

            report["elapsed_sec"] = round(time.time() - t0, 2)
            report_path = job_dir / "report.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            artifacts = [
                {"kind": "audio", "label": "鎭㈠鍚庨煶棰?(x+未-未')", "filename": "recovered.wav", "url": f"/files/{job_id}/recovered.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕-鎭㈠鍓嶈緭鍏?, "filename": "vc_input.wav", "url": f"/files/{job_id}/vc_input.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕-鎭㈠鍚庤緭鍏?, "filename": "vc_recovered.wav", "url": f"/files/{job_id}/vc_recovered.wav"},
                {"kind": "json", "label": "澶勭悊鎶ュ憡", "filename": "report.json", "url": f"/files/{job_id}/report.json"},
            ]
            return {"message": f"闊抽鎭㈠瀹屾垚锛堣€楁椂 {report['elapsed_sec']}s锛?, "artifacts": artifacts}

        # Attack step
        atk_res = run_attack(
            vc.model, x_mel, y_mel, u_mel=u_mel,
            approach=approach, eps=eps, lam=lam, lr=lr, n_iters=n_iters,
            robust_eot=robust_eot, band_aware=band_aware,
        )
        adv_path = str(job_dir / "protected.wav")
        adv_wav = vc.save_mel_as_wav(atk_res.output_mel, adv_path)

        # Recovery step (for full_pipeline)
        rec_res = None
        rec_wav = None
        rec_path = str(job_dir / "recovered.wav")
        if mode == "full_pipeline":
            rec_res = run_recovery(
                vc.model, atk_res.output_mel, y_mel, u_mel=u_mel, x_mel_ref=x_mel,
                approach=approach, eps=eps, lam=lam, lr=lr, n_iters=n_iters,
                robust_eot=robust_eot, band_aware=band_aware,
            )
            rec_wav = vc.save_mel_as_wav(rec_res.output_mel, rec_path)

        # White-box VC comparison (OI / AI / RI)
        vc_oi_path = str(job_dir / "vc_orig.wav")
        vc_ai_path = str(job_dir / "vc_protected.wav")
        vc.save_mel_as_wav(vc.convert_mels(u_mel, x_mel), vc_oi_path)
        vc.save_mel_as_wav(vc.convert_mels(u_mel, atk_res.output_mel), vc_ai_path)

        emb_x = sv.embed_file(x_path)
        sim_oi = sv.cosine_similarity(sv.embed_file(vc_oi_path), emb_x)
        sim_ai = sv.cosine_similarity(sv.embed_file(vc_ai_path), emb_x)

        q_adv = evaluate_audio_quality(x_raw_trim, adv_wav, vc.sample_rate)
        report["speaker_verification"] = {
            "OI_clean_vc_sim": round(sim_oi, 4),
            "OI_clone_success": sim_oi >= SV_THRESHOLD,
            "AI_protected_vc_sim": round(sim_ai, 4),
            "AI_clone_success": sim_ai >= SV_THRESHOLD,
        }
        report["audio_quality"] = {"protected": q_adv}

        artifacts.append({"kind": "audio", "label": "淇濇姢鍚庨煶棰?(x+未)", "filename": "protected.wav", "url": f"/files/{job_id}/protected.wav"})

        if rec_res is not None and rec_wav is not None:
            vc_ri_path = str(job_dir / "vc_recovered.wav")
            vc.save_mel_as_wav(vc.convert_mels(u_mel, rec_res.output_mel), vc_ri_path)
            sim_ri = sv.cosine_similarity(sv.embed_file(vc_ri_path), emb_x)
            q_rec = evaluate_audio_quality(x_raw_trim, rec_wav, vc.sample_rate)

            report["speaker_verification"]["RI_recovered_vc_sim"] = round(sim_ri, 4)
            report["speaker_verification"]["RI_clone_success"] = sim_ri >= SV_THRESHOLD
            report["audio_quality"]["recovered"] = q_rec

            mel_fig = str(job_dir / "mel_perturbation.png")
            curve_fig = str(job_dir / "optimization_curves.png")
            plot_mel_and_perturbation(
                x_mel.cpu().numpy(), atk_res.output_mel.cpu().numpy(), rec_res.output_mel.cpu().numpy(),
                mel_fig, title_prefix=f"[{approach.upper()}] ",
            )
            plot_optimization_curves(
                atk_res.loss_history, atk_res.sim_orig_history, atk_res.sim_tgt_history,
                rec_res.loss_history, rec_res.sim_orig_history, rec_res.sim_tgt_history,
                log_interval=50, out_path=curve_fig,
            )

            artifacts.extend([
                {"kind": "audio", "label": "鎭㈠鍚庨煶棰?(x+未-未')", "filename": "recovered.wav", "url": f"/files/{job_id}/recovered.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕瀵规瘮-鍘熷杈撳叆(OI)", "filename": "vc_orig.wav", "url": f"/files/{job_id}/vc_orig.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕瀵规瘮-淇濇姢杈撳叆(AI)", "filename": "vc_protected.wav", "url": f"/files/{job_id}/vc_protected.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕瀵规瘮-鎭㈠杈撳叆(RI)", "filename": "vc_recovered.wav", "url": f"/files/{job_id}/vc_recovered.wav"},
                {"kind": "image", "label": "姊呭皵棰戣氨涓庢壈鍔ㄧ儹鍔涘浘", "filename": "mel_perturbation.png", "url": f"/files/{job_id}/mel_perturbation.png"},
                {"kind": "image", "label": "鏀诲嚮涓庢仮澶嶄紭鍖栨敹鏁涙洸绾?, "filename": "optimization_curves.png", "url": f"/files/{job_id}/optimization_curves.png"},
            ])
            msg = (
                f"淇濇姢涓庢仮澶嶅畬鎴愶紙{approach}, {n_iters}姝? 鑰楁椂 {time.time() - t0:.1f}s锛夛綔"
                f"d-vector 鐩镐技搴︼細鍘熷 {sim_oi:.3f} 鈫?淇濇姢 {sim_ai:.3f} 鈫?鎭㈠ {sim_ri:.3f}"
            )
        else:
            artifacts.extend([
                {"kind": "audio", "label": "VC鍏嬮殕瀵规瘮-鍘熷杈撳叆(OI)", "filename": "vc_orig.wav", "url": f"/files/{job_id}/vc_orig.wav"},
                {"kind": "audio", "label": "VC鍏嬮殕瀵规瘮-淇濇姢杈撳叆(AI)", "filename": "vc_protected.wav", "url": f"/files/{job_id}/vc_protected.wav"},
            ])
            msg = (
                f"璇煶淇濇姢瀹屾垚锛坽approach}, {n_iters}姝? 鑰楁椂 {time.time() - t0:.1f}s锛夛綔"
                f"d-vector 鐩镐技搴︼細鍘熷 {sim_oi:.3f} 鈫?淇濇姢 {sim_ai:.3f}"
            )

        report["elapsed_sec"] = round(time.time() - t0, 2)
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        artifacts.append({"kind": "json", "label": "澹扮汗鐩镐技搴︿笌闊宠川璇勬祴鎶ュ憡", "filename": "report.json", "url": f"/files/{job_id}/report.json"})

        return {"message": msg, "artifacts": artifacts}

    except HTTPException as he:
        return JSONResponse(status_code=he.status_code, content={"error": str(he.detail)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"绠楁硶澶勭悊澶辫触: {type(e).__name__}: {e}"})
