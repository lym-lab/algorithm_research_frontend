"""Serve AlignMark inference on the local CPU."""
import json
import os
import re
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import soundfile as sf
import torch
import torchaudio
from flask import Flask, abort, jsonify, request, send_from_directory

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 51 * 1024 * 1024
origin = "http://127.0.0.1:5173"


def load_model():
    default = Path(__file__).resolve().parents[2] / "AlignMark_本地镜像/upstream/AlignMark"
    directory = Path(os.environ.get("ALIGNMARK_MODEL_DIR", default)).resolve()
    checkpoint = directory / "weight.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing AlignMark weights: {checkpoint}")
    sys.path.insert(0, str(directory))
    from main import WatermarkInferencer, build_cfg

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    # The upstream tokenizer resolves its own weights relative to the model directory.
    with chdir(directory):
        model = WatermarkInferencer(build_cfg("cpu"))
        model.load_model(str(checkpoint))
    model.fusion_model.eval()
    return model


@torch.inference_mode()
def embed_audio(waveform, rate, payload):
    # Match the upstream embed path, using SoundFile for Windows audio I/O.
    audio = torch.from_numpy(waveform).reshape(1, 1, -1)
    if rate != model.sample_rate:
        audio = torchaudio.functional.resample(audio, rate, model.sample_rate)
    message = torch.tensor([[int(bit) for bit in payload]])
    features = model.vae.encode(audio)
    marked = model.vae.decode(model.model(features, message))
    length = min(audio.shape[-1], marked.shape[-1])
    return model.fusion_model(audio[..., :length], marked[..., :length]).flatten().numpy()


@app.before_request
def local_only():
    if request.host != "127.0.0.1:8765" or request.headers.get("Origin") not in (None, origin):
        abort(403)


@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"] = origin
    return response


@app.post("/alignmark/embed")
def embed():
    upload = request.files.get("input_file")
    try:
        payload = json.loads(request.form.get("parameters", "{}"))["payload"]
        if not isinstance(payload, str) or not re.fullmatch("[01]{16}", payload):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return jsonify(error="请输入 16 个二进制数字。"), 400
    if not upload:
        return jsonify(error="请选择音频。"), 400
    try:
        with sf.SoundFile(upload.stream) as audio:
            rate = audio.samplerate
            if not 0 < audio.frames / rate <= 60 or audio.channels > 8:
                return jsonify(error="请选择 60 秒以内、最多 8 声道的音频。"), 400
            waveform = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    except (RuntimeError, ValueError):
        return jsonify(error="无法读取音频，请选择 WAV 或 FLAC 文件。"), 400
    filename = f"{uuid4().hex}.wav"
    try:
        watermarked = embed_audio(waveform, rate, payload)
        sf.write(Path(results) / filename, watermarked, model.sample_rate)
    except RuntimeError:
        app.logger.exception("Local AlignMark inference failed")
        return jsonify(error="本机推理失败，请检查音频长度和后端日志。"), 422
    return jsonify(message="本机已生成含 16 位水印的音频。", artifacts=[dict(
        kind="audio", label="水印音频", filename="alignmark.wav", url=f"/results/{filename}")])


@app.get("/results/<filename>")
def result(filename):
    return send_from_directory(results, filename, mimetype="audio/wav")


if __name__ == "__main__":
    model = load_model()
    with TemporaryDirectory(prefix="alignmark_results_") as results:
        app.run(host="127.0.0.1", port=8765, threaded=False)
