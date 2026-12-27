import json
import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import soundfile as sf
import huggingface_hub as hf
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

_orig_cached_download = hf.cached_download


def cached_download_compat(url, use_auth_token=None, **kwargs):
    return _orig_cached_download(url, token=use_auth_token, **kwargs)


hf.cached_download = cached_download_compat

from inference.anonymization import InferenceAnonymizer
from inference.asr import InferenceASR
from inference.tts import InferenceTTS

app = FastAPI(title="GAN Speaker Anonymization API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {}

MAX_UPLOAD_BYTES = 100 * 1024 * 1024

DATA_DIR = ROOT / "data" / "api_uploads"
VECTORS_DIR = ROOT / "original_speaker_embeddings"
ANON_RESULTS_DIR = ROOT / "results" / "speaker_embeddings" / "gan"
ASR_RESULTS_DIR = ROOT / "results" / "transcription" / "asr_improved_tts-phn_en"
TTS_RESULTS_DIR = ROOT / "results" / "speech" / "api"


@app.on_event("startup")
def load_models():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    STATE["device"] = device
    STATE["anonymizer"] = InferenceAnonymizer(
        model_name="gan",
        data_dir=ROOT / "data" / "api_uploads",
        vectors_dir=VECTORS_DIR,
        results_dir=ANON_RESULTS_DIR,
        model_dir=ROOT / "models",
        device=device,
    )
    STATE["asr"] = InferenceASR(
        model_name="asr_improved_tts-phn_en.zip",
        results_dir=ASR_RESULTS_DIR,
        data_dir=ROOT / "data" / "api_uploads",
        model_dir=ROOT / "models",
        device=device,
    )
    STATE["tts"] = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=ROOT / "models",
        results_dir=TTS_RESULTS_DIR,
        device=device,
        data_dir=ROOT / "data" / "api_uploads",
        output_sr=48000,
    )
    STATE["model_loaded"] = True


@app.get("/health")
def health():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "model_loaded": STATE.get("model_loaded", False),
    }


@app.post("/api/anonymize")
async def anonymize(
    input_file: UploadFile | None = File(None),
    file: UploadFile | None = File(None),
    parameters: str = Form("{}"),
):
    upload = input_file or file

    if upload is None:
        raise HTTPException(status_code=400, detail="missing audio file field: input_file or file")

    if not STATE.get("model_loaded"):
        raise HTTPException(status_code=503, detail="models are not loaded yet")

    try:
        request_parameters = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="parameters must be a valid JSON object")

    if not isinstance(request_parameters, dict):
        raise HTTPException(status_code=400, detail="parameters must be a JSON object")

    suffix = Path(upload.filename or "").suffix.lower()
    if suffix != ".wav":
        raise HTTPException(status_code=400, detail="only .wav files are accepted in this demo")

    task_id = uuid.uuid4().hex[:8]
    dataset = f"api_{task_id}"
    data_dir = DATA_DIR / dataset
    data_dir.mkdir(parents=True, exist_ok=True)

    input_path = data_dir / "input.wav"
    content = await upload.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="audio file exceeds the 100 MB limit")

    input_path.write_bytes(content)

    try:
        input_info = sf.info(input_path)
    except Exception:
        raise HTTPException(status_code=400, detail="unable to decode the uploaded WAV file")

    (data_dir / "wav.scp").write_text(f"utt1 {input_path}\n", encoding="utf-8")
    (data_dir / "utt2spk").write_text("utt1 spk1\n", encoding="utf-8")
    (data_dir / "spk2gender").write_text("spk1 f\n", encoding="utf-8")

    anonymizer = STATE["anonymizer"]
    asr = STATE["asr"]
    tts = STATE["tts"]

    anon_embeddings, _ = anonymizer.anonymize_embeddings(
        dataset=dataset,
        emb_level="spk",
    )

    texts, utt2spk, _ = asr.recognize_speech(dataset=dataset)

    wav_scp, _ = tts.read_texts(
        dataset=dataset,
        texts=texts,
        anon_embeddings=anon_embeddings,
        utt2spk=utt2spk,
        force_compute=True,
        text_is_phonemes=True,
        save_wav=True,
    )

    output_path = Path(wav_scp["utt1"])
    output_info = sf.info(output_path)

    result = {
        "task_id": task_id,
        "status": "success",
        "asr_phonemes": texts.get("utt1", ""),
        "received_parameters": request_parameters,
        "original_audio": {
            "filename": upload.filename,
            "sample_rate": input_info.samplerate,
            "channels": input_info.channels,
            "duration_s": round(input_info.frames / input_info.samplerate, 6),
            "size_bytes": input_path.stat().st_size,
        },
        "anonymized_audio": {
            "filename": output_path.name,
            "sample_rate": output_info.samplerate,
            "channels": output_info.channels,
            "duration_s": round(output_info.frames / output_info.samplerate, 6),
            "size_bytes": output_path.stat().st_size,
        },
    }

    result_path = TTS_RESULTS_DIR / f"api_{task_id}" / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    output_audio_url = f"/outputs/{task_id}/output.wav"
    result_json_url = f"/outputs/{task_id}/result.json"

    return {
        "message": "语音匿名化处理完成",
        "task_id": task_id,
        "status": "success",
        "output_audio_url": output_audio_url,
        "result_json_url": result_json_url,
        "asr_phonemes": texts.get("utt1", ""),
        "original_audio": result["original_audio"],
        "anonymized_audio": result["anonymized_audio"],
        "artifacts": [
            {
                "kind": "audio",
                "label": "匿名语音",
                "filename": "output.wav",
                "url": output_audio_url,
            },
            {
                "kind": "json",
                "label": "处理报告",
                "filename": "result.json",
                "url": result_json_url,
            },
        ],
    }


SAMPLE_WAV = ROOT / "data" / "sample" / "english_test" / "utt1.wav"


@app.get("/sample.wav")
def sample_wav():
    if not SAMPLE_WAV.exists():
        raise HTTPException(status_code=404, detail="sample wav not found")
    return FileResponse(SAMPLE_WAV, media_type="audio/wav", filename="sample.wav")


@app.get("/outputs/{task_id}/input.wav")
def download_input(task_id: str):
    input_path = DATA_DIR / f"api_{task_id}" / "input.wav"
    if not input_path.exists():
        raise HTTPException(status_code=404, detail="input audio not found")
    return FileResponse(input_path, media_type="audio/wav", filename="input.wav")


@app.get("/outputs/{task_id}/output.wav")
def download_output(task_id: str):
    output_path = TTS_RESULTS_DIR / f"api_{task_id}" / "utt1.wav"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="output audio not found")
    return FileResponse(output_path, media_type="audio/wav", filename="output.wav")


@app.get("/outputs/{task_id}/result.json")
def download_result(task_id: str):
    result_path = TTS_RESULTS_DIR / f"api_{task_id}" / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="result json not found")
    return FileResponse(result_path, media_type="application/json", filename="result.json")


FRONTEND_DIR = ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
