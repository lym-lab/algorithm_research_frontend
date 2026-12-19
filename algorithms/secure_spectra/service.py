"""SecureSpectra HTTP adapter for the course platform."""
from pathlib import Path
import json
import os
import tempfile
import threading
import time
import uuid

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import infer

METHOD = "secure_spectra"
OUTPUT = Path(os.environ.get("OUTPUT_DIR", "./results")).resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
TTL = 3600
MAX_BYTES = 10 * 1024 * 1024
torch.set_num_threads(2)
signer, verifier = infer.models.SignatureNet(), infer.models.VerifierNet()
for model, filename in [(signer, "best_model_sign_libri.pt"), (verifier, "best_model_verify_libri.pt")]:
    model.load_state_dict(torch.load(infer.REPO / filename, map_location="cpu", weights_only=True))
    model.eval()
slot = threading.BoundedSemaphore(1)
app = FastAPI()

@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
app.mount("/files", StaticFiles(directory=OUTPUT), name="files")

@app.get("/health")
def health():
    return {"status": "ok", "device": "cpu", "method": METHOD}

def process(data, mode, job):
    import io
    info = sf.info(io.BytesIO(data))
    if info.format not in ("WAV", "WAVEX") or info.frames / info.samplerate > 30:
        raise ValueError("仅支持最长 30 秒的 WAV")
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if sr < 8000 or sr > 96000 or audio.shape[1] > 2 or len(audio) / sr > 30 or len(audio) == 0:
        raise ValueError("仅支持 8–96 kHz、单/双声道、最长 30 秒的 WAV")
    audio = audio[:round(5.44 * sr)].mean(axis=1)
    audio = librosa.resample(audio, orig_sr=sr, target_sr=24000)
    audio = librosa.util.fix_length(audio, size=130560)
    if not np.isfinite(audio).all():
        raise ValueError("音频含非有限数值")
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=24000, n_mels=128), ref=np.max)
    lo, hi = float(mel.min()), float(mel.max())
    if hi <= lo:
        raise ValueError("音频无有效频谱")
    x = torch.from_numpy(((mel - lo) / (hi - lo)).astype(np.float32))[None, None]
    with torch.inference_mode():
        score = verifier(x).item()
        report = {"mode": mode, "input_signature_score": score,
                  "note": "评分表示模型对签名的响应，未经校准，不能单独判定声音是否克隆。"}
        if mode == "sign":
            signed = signer(x)
            report["signed_mel_score"] = verifier(signed).item()
            signed_db = signed[0, 0].numpy() * (hi - lo) + lo
            np.random.seed(0)
            mel_power = librosa.db_to_power(signed_db)
            chunks = [
                librosa.feature.inverse.mel_to_stft(
                    mel_power[:, i:i+4], sr=24000, n_fft=2048
                )
                for i in range(0, mel_power.shape[1], 4)
            ]
            magnitude = np.concatenate(chunks, axis=1)
            wav = librosa.griffinlim(
                magnitude, n_fft=2048, hop_length=512, n_iter=32
            )
            sf.write(job / "signed.wav", wav, 24000)
            remel = librosa.power_to_db(librosa.feature.melspectrogram(y=wav, sr=24000, n_mels=128), ref=np.max)
            rlo, rhi = float(remel.min()), float(remel.max())
            report["reconstructed_wav_score"] = verifier(torch.from_numpy(((remel-rlo)/(rhi-rlo)).astype(np.float32))[None, None]).item() if rhi > rlo else None
    (job / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = [{"kind": "json", "label": "签名评分报告", "filename": "report.json", "url": f"/files/{job.name}/report.json"}]
    if mode == "sign":
        artifacts.insert(0, {"kind": "audio", "label": "签名音频", "filename": "signed.wav", "url": f"/files/{job.name}/signed.wav"})
    return {"message": "处理完成", "artifacts": artifacts}

def cleanup():
    import shutil
    for path in OUTPUT.iterdir():
        if path.is_dir() and time.time() - path.stat().st_mtime > TTL:
            shutil.rmtree(path, ignore_errors=True)

@app.post("/process")
async def endpoint(audio: UploadFile = File(...), method_id: str = Form(...), parameters: str = Form("{}")):
    if method_id != METHOD:
        raise HTTPException(400, detail="方法 ID 不匹配")
    try:
        params = json.loads(parameters)
        mode = params.get("mode", "sign")
        if mode not in ("sign", "verify"):
            raise ValueError()
    except (ValueError, AttributeError):
        raise HTTPException(400, detail="参数格式错误")
    data = await audio.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, detail="文件超过 10 MB")
    if not slot.acquire(blocking=False):
        raise HTTPException(429, detail="服务繁忙，请稍后重试")
    job = OUTPUT / uuid.uuid4().hex
    try:
        cleanup()
        job.mkdir()
        return await run_in_threadpool(process, data, mode, job)
    except Exception as exc:
        import shutil
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(400, detail="无法处理音频，请上传有效的单声道或双声道 WAV") from exc
    finally:
        slot.release()
