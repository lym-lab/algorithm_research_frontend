"""Local OHNN service. Run from this directory with Python 3.14."""
import argparse
import hashlib
import io
import json
import sys
import secrets
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from flask import Flask, request, send_file
from scipy.signal import resample_poly
from loh import LOH

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=6*1024**2, TRUSTED_HOSTS=["127.0.0.1","localhost"])
results = {}
origins = {"http://" + h + ":" + p for h in ("localhost","127.0.0.1") for p in ("5173","4173")}


def load_converter(base):
    sys.path.insert(0, str(base / "third_party/OpenVoice-main"))
    from openvoice.models import SynthesizerTrn
    from openvoice.mel_processing import spectrogram_torch
    root = base / "weights/openvoice"
    config = root / "config.json"
    weights = root / "checkpoint.pth"
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta = dict(model="myshell-ai/OpenVoiceV2/converter", weights_sha256=digest(weights),
                config_sha256=digest(config), dim=256, sampling_rate=22050,
                preprocessing="mono float32, scipy resample_poly, OpenVoice spectrogram center=False, full utterance")
    if (meta["weights_sha256"] != "9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e"
            or meta["config_sha256"] != "9dfff60350b8c63f2c664efd92a61b2516efb22671466960f0e5dfebd881fa47"):
        raise ValueError("Expected the OpenVoice V2 converter and configuration listed in README")
    model = SynthesizerTrn(0, 513, n_speakers=0, **json.loads(config.read_text())["model"]).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])

    def spectrogram(x, rate):
        if rate != 22050:
            x = resample_poly(x, 22050, rate)
        return spectrogram_torch(torch.from_numpy(x)[None], 1024, 22050, 256, 1024, center=False)
    return model, spectrogram, meta


@torch.no_grad()
def make_cache(folder):
    files = {p.name: p for p in folder.rglob("*.flac")}
    rows = json.loads(Path("manifest.json").read_text())
    vectors = []
    for path in rows["paths"]:
        x, rate = sf.read(files[Path(path).name], dtype="float32", always_2d=True)
        vectors.append(model.ref_enc(spec(x.mean(1), rate).transpose(1, 2)))
    np.savez_compressed("openvoice.npz", x=torch.cat(vectors).numpy(),
                        encoder_provenance=json.dumps(meta), **rows)


@app.before_request
def local_only():
    if request.origin and request.origin not in origins:
        return {"error":"请从本机 Vite 页面访问"}, 403


@app.after_request
def cors(response):
    if request.origin in origins:
        response.headers["Access-Control-Allow-Origin"] = request.origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.vary.add("Origin")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def oversized(_):
    return {"error":"上传超过大小限制"}, 413


@app.get("/audio/<key>")
def audio(key):
    if key not in results:
        return {"error":"结果已失效"}, 404
    return send_file(io.BytesIO(results[key]), mimetype="audio/wav", download_name="result.wav")


@app.post("/process")
@torch.no_grad()
def process():
    try:
        if request.form.get("method_id") != "ohnn_voice" or json.loads(request.form.get("parameters","")) != {}:
            raise ValueError
        raw = request.files["audio"].read()
        if len(raw) > 5*1024**2:
            return oversized(None)
        with sf.SoundFile(io.BytesIO(raw)) as f:
            if (f.format not in ("WAV","WAVEX") or f.channels > 2 or
                not 8000 <= f.samplerate <= 48000 or not 1 <= len(f)/f.samplerate <= 20):
                raise ValueError
            rate = f.samplerate
            x = f.read(dtype="float32",always_2d=True).mean(1)
            if not np.isfinite(x).all() or x.std() < 1e-5 or np.abs(x).max() > 1.1:
                raise ValueError
    except (KeyError, ValueError, sf.LibsndfileError):
        return {"error":"请提交 1 至 20 秒的有效 WAV 语音，方法 ID 为 ohnn_voice，参数为 {}"},400
    y = spec(x,rate)
    src = model.ref_enc(y.transpose(1,2))
    artifacts = []
    for label, name, target in [("普通重建","reconstruction",src),("OHNN 匿名化","anonymous",loh(src))]:
        torch.manual_seed(50)
        out = model.voice_conversion(y,torch.tensor([y.size(-1)]),src.unsqueeze(-1),
                                     target.unsqueeze(-1),tau=0.3)[0][0,0].numpy()
        buf = io.BytesIO()
        sf.write(buf,out,22050,format="WAV",subtype="PCM_16")
        key = secrets.token_hex(16)
        if len(results) >= 20:
            results.pop(next(iter(results)))
        results[key] = buf.getvalue()
        artifacts.append(dict(kind="audio",label=label,filename=name+".wav",url="/audio/"+key))
    return {"message":"已生成两段对照语音","artifacts":artifacts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,default=Path("."))
    parser.add_argument("--cache",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, spec, meta = load_converter(args.base.resolve())
    if args.cache:
        make_cache(args.cache)
    else:
        state = torch.load(args.base/"runs/penalty/w80/checkpoint.pt",map_location="cpu",weights_only=True)
        if state["encoder_provenance"] != meta or (state["epoch"],state["cosine_weight"]) != (80,80):
            raise ValueError("需要匹配的 OpenVoice V2 权重 80、80 轮模型")
        loh = LOH(dim=256).eval()
        loh.load_state_dict(state["model"])
        app.run(host="127.0.0.1",port=8111,threaded=False)
