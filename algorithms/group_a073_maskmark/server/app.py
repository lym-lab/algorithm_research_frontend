import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from maskmark.infer import ATTACKS, MaskMarkInference, load_audio
from maskmark.visualize import save_artifacts

METHOD = 'group_a073_maskmark'
LIMIT = 25 * 1024 * 1024
FILES = {'output.wav': ('audio', 'Processed audio', 'audio/wav'),
         'analysis.png': ('image', 'MaskMark analysis', 'image/png'),
         'report.json': ('json', 'Watermark report', 'application/json')}
WORK = Path(os.getenv('MASKMARK_WORK_DIR', 'runs/jobs')).resolve()
TTL = int(os.getenv('MASKMARK_TTL_SECONDS', '3600'))
engine = MaskMarkInference(os.getenv('MASKMARK_CHECKPOINT') or None, os.getenv('MASKMARK_DEVICE', 'cpu'))
lock = threading.Lock()
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return JSONResponse({'error': str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({'error': 'Invalid or missing form fields'}, status_code=422)


def cleanup():
    if WORK.is_dir():
        for folder in WORK.iterdir():
            if re.fullmatch('[0-9a-f]{32}', folder.name) and not folder.is_symlink():
                marker = folder / 'report.json'
                if marker.is_file() and time.time() - marker.stat().st_mtime >= TTL:
                    shutil.rmtree(folder, ignore_errors=True)


@app.middleware('http')
async def handle_errors(request, call_next):
    try:
        cleanup()
        return await call_next(request)
    except Exception:
        logging.exception('MaskMark request failed')
        return JSONResponse({'error': 'Audio processing failed'}, status_code=500,
                            headers={'Access-Control-Allow-Origin': '*'})


@app.get('/health')
def health():
    return dict(status='ok', device=str(engine.device), checkpoint_loaded=engine.checkpoint_loaded,
                method_id=METHOD, calibrated_threshold=engine.calibrated_threshold)


def parse_parameters(raw):
    params = json.loads(raw)
    if not isinstance(params, dict) or params.keys() - {'mode', 'key_id', 'threshold', 'attack_type'}:
        raise ValueError('Expected a JSON object with supported parameters')
    if params.get('mode', 'embed_and_verify') not in ('embed_and_verify', 'embed', 'detect'):
        raise ValueError('Unsupported mode')
    key = params.get('key_id', 0)
    if type(key) is not int or not 0 <= key < 64:
        raise ValueError('key_id must be an integer from 0 to 63')
    threshold = params.get('threshold', .62)
    if type(threshold) not in (int, float) or not .5 <= threshold <= 1:
        raise ValueError('threshold must be between 0.5 and 1')
    if params.get('attack_type', 'none') not in ATTACKS:
        raise ValueError('Unsupported attack_type')
    return params


@app.post('/process')
def process(audio: UploadFile, method_id: str = Form(...), parameters: str = Form(...)):
    if method_id != METHOD:
        raise HTTPException(400, 'Invalid method_id')
    data = audio.file.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        raise HTTPException(413 if data else 400, 'Provide a non-empty audio file up to 25 MB')
    try:
        params = parse_parameters(parameters)
        waveform, rate = load_audio(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    job = uuid.uuid4().hex
    folder = WORK / job
    with lock:
        result = engine.process(waveform, rate, **params)
        folder.mkdir(parents=True)
        try:
            save_artifacts(folder, result)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    artifacts = [dict(kind=kind, label=label, filename=name, url=f'/files/{job}/{name}')
                 for name, (kind, label, _) in FILES.items()]
    message = 'Processing complete' if engine.checkpoint_loaded else 'Untrained demo · results are illustrative'
    return dict(message=message, artifacts=artifacts)


@app.get('/files/{job_id}/{filename}')
def artifact(job_id: str, filename: str):
    if not re.fullmatch('[0-9a-f]{32}', job_id) or filename not in FILES:
        raise HTTPException(404, 'Unknown artifact')
    path = WORK / job_id / filename
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Missing or expired artifact')
    return FileResponse(path, media_type=FILES[filename][2])
