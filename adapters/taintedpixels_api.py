import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.exceptions import RequestValidationError

app = FastAPI(title="TaintedPixels Course Adapter")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ROOT = Path(os.environ["TP_SOURCE_ROOT"]).resolve()
CONFIG = ROOT / "configs" / "default.yaml"

RESULTS = Path(tempfile.mkdtemp(prefix="taintedpixels-course-"))
atexit.register(shutil.rmtree, RESULTS, ignore_errors=True)

LOCK = threading.Lock()
MAX_BYTES = 100 * 1024 * 1024


def error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return error("Invalid upload or request fields.", 422)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "method": "taintedpixels",
        "source_available": (ROOT / "protect" / "run.py").is_file()
    }


@app.post("/process")
def process(
    file: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form(...)
):
    if method_id != "taintedpixels":
        return error("Invalid method ID.")

    try:
        if json.loads(parameters) != {}:
            return error("This method uses fixed default parameters.")
    except ValueError:
        return error("Invalid parameter JSON.")

    if Path(file.filename or "").suffix.lower() != ".mp4":
        return error("Please upload an MP4 video.")

    if not LOCK.acquire(blocking=False):
        return error("Another protection task is running.", 503)

    job = RESULTS / uuid.uuid4().hex
    keep_result = False

    try:
        job.mkdir()
        source = job / "input.mp4"
        output = job / "protected.mp4"

        size = 0
        with source.open("wb") as dst:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BYTES:
                    return error("Video exceeds 100 MB.", 413)
                dst.write(chunk)

        if not size:
            return error("Empty input file.")

        completed = subprocess.run(
            [
                sys.executable, "-m", "protect.run",
                "--input", str(source),
                "--output", str(output),
                "--config", str(CONFIG),
            ],
            cwd=str(ROOT),
            capture_output=True,
            timeout=600
        )

        if completed.returncode != 0 or not output.is_file():
            print(completed.stderr.decode(errors="replace"))
            return error("Protection processing failed.", 500)

        keep_result = True

        return {
            "message": "Protection completed",
            "artifacts": [
                {
                    "kind": "video",
                    "label": "Protected video",
                    "filename": "protected.mp4",
                    "url": f"/files/{job.name}/protected.mp4"
                }
            ]
        }

    except subprocess.TimeoutExpired:
        return error("Protection processing timed out.", 504)

    except Exception as exc:
        print(exc)
        return error("Protection processing failed.", 500)

    finally:
        file.file.close()
        (job / "input.mp4").unlink(missing_ok=True)
        if not keep_result:
            shutil.rmtree(job, ignore_errors=True)
        LOCK.release()


@app.get("/files/{job_id}/protected.mp4")
def download(job_id: uuid.UUID):
    path = RESULTS / job_id.hex / "protected.mp4"

    if not path.is_file():
        return error("Result file not found.", 404)

    return FileResponse(path, media_type="video/mp4")