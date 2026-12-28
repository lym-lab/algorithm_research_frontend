"""单机实验台和课程前端共用推理服务。课程前端的输出有时限，仅暂存在内存。"""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter

import numpy as np
from flask import Flask, Request, jsonify, request, send_from_directory
from runtime import torch
import torchaudio
import soundfile as sf
from werkzeug.exceptions import RequestEntityTooLarge

from privacy import encode_private
from course_api import attach
from watermark import RATE, BLOCK, CONDITIONS, pcm16, load_model, decode

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device(os.environ.get("LAB_DEVICE") or
                      ("cuda" if torch.cuda.is_available() else "cpu"))
torch.set_num_threads(min(4, os.cpu_count() or 1))
class LabRequest(Request):
    max_form_parts = 12

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        # 总请求先限制为约 12 MiB，不在项目磁盘留下音频副本。
        return io.BytesIO()


app = Flask(__name__, static_folder="web", static_url_path="/web")
app.request_class = LabRequest
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 ** 2 + 65536
app.json.ensure_ascii = False
guard = Lock()


@app.after_request
def local_only(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "media-src 'self' blob: data:; connect-src 'self' blob:; frame-ancestors 'none'; object-src 'none'")
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/samples/<name>")
def sample(name):
    return send_from_directory(ROOT / "samples", name, mimetype="audio/wav")


def missing():
    files = ["model.pt", "detector.pt", "encodec_24khz-d7cc33bc.th", "embedding_model.ckpt",
             "calibration.npz"] + [f"codebooks_vq/codebook_{d}bit_r1.npy" for d in (4,5,6)]
    return [name for name in files if not (ROOT / "weights" / name).is_file()]


@app.get("/api/info")
def info():
    items = [{"name": f"英文朗读 {i:02d}", "url": "/samples/" + f.name}
             for i, f in enumerate(sorted((ROOT / "samples").glob("*.wav")), 1)]
    absent = missing()
    return jsonify(ready=not absent, device=DEVICE.type.upper(), samples=items, missing=absent)


class InvalidInput(Exception):
    pass


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="请求过大或字段过多，请只上传一条 12 MB 以内的音频。"), 413


def read_audio(upload, target):
    if not upload:
        raise InvalidInput("请选择音频文件。")
    raw = upload.read(12*1024**2+1)
    if len(raw) > 12*1024**2:
        raise RequestEntityTooLarge()
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            if f.format not in ("WAV", "WAVEX", "OGG", "FLAC", "MP3"):
                raise InvalidInput("支持 WAV、MP3、FLAC 或 OGG 音频。")
            sr = f.samplerate
            if sr not in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000):
                raise InvalidInput("请使用 8 至 96 kHz 的常用音频采样率。")
            if f.channels not in (1, 2):
                raise InvalidInput("请提供单声道或双声道音频。")
            if not sr <= f.frames <= sr*30:
                raise InvalidInput("音频时长须在 1 至 30 秒之间。")
            x = f.read(frames=sr*30+1, dtype="float32", always_2d=True).mean(1)
    except (sf.SoundFileError, ValueError, OSError):
        raise InvalidInput("音频无法解码，请检查文件格式和内容。") from None
    if len(x) < sr or len(x) > sr*30 or not np.isfinite(x).all() or abs(x).max() > 8:
        raise InvalidInput("音频采样数据异常，或实际时长超出限制。")
    if float(np.sqrt(np.mean(x*x))) < 1e-5:
        raise InvalidInput("音频接近静音，请选择有声片段。")
    wave = torch.from_numpy(x).reshape(1, 1, -1)
    return torchaudio.functional.resample(wave, sr, target).to(DEVICE)


def data_file(label, filename, raw, audio=False):
    mime = "audio/wav" if audio else "application/json"
    return dict(label=label, name=filename, audio=audio,
                url=f"data:{mime};base64," + base64.b64encode(raw).decode("ascii"))


def wav(label, name, x):
    buffer = io.BytesIO()
    sf.write(buffer, x.flatten().cpu().numpy(), RATE, format="WAV", subtype="PCM_16")
    return data_file(label, name, buffer.getvalue(), True)


def metric(label, value):
    return {"label":label, "value":str(value)}


def binary(row):
    return "".join(str(int(x)) for x in row.tolist())


def run_latent(upload, form):
    mode = form.get("mode","embed")
    bits = form.get("bits","").strip()
    attack = form.get("attack","clean")
    if mode not in ("embed","detect") or attack not in CONDITIONS:
        raise InvalidInput("请选择有效的水印操作与重编码条件。")
    if mode == "detect" and attack != "clean":
        raise InvalidInput("仅检测模式不执行重编码。")
    if (bits or mode=="embed") and not re.fullmatch("[01]{16}",bits):
        raise InvalidInput("水印消息须为 16 位二进制数。")
    x = read_audio(upload, RATE)
    m = load_model(DEVICE)
    files, metrics = [], []
    result = dict(method="latent", mode=mode, original_bits=bits or None, attack=attack,
                  duration_s=round(x.shape[-1]/RATE, 5), threshold=m.threshold)
    if mode == "embed":
        x = pcm16(0.95*x/x.abs().max())
        message = torch.tensor([[int(a) for a in bits]], device=DEVICE)
        marked = pcm16(m.embed(x, message))
        files.append(wav("水印音频", "marked.wav", marked))
        snr = 10*torch.log10(x.square().sum()/(x-marked).square().sum().clamp_min(1e-12))
        result.update(snr_db=round(snr.item(), 3))
        x = pcm16(m.transcode(marked, attack))
        if attack != "clean":
            files.append(wav("重编码音频", attack+".wav", x))
    scores, logits = m.read(x)
    score, detected, predicted = decode(scores, logits, m.threshold)
    ok = bool(detected[0])
    recovered = binary(predicted[0]) if ok else None
    values = [round(s,6) for s in scores[0].tolist()]
    metrics.extend([metric("检出分数", f"{score.item():.4f}"), metric("判决阈值", f"{m.threshold:.4f}")])
    summary = "已检出水印" if ok else "未检出水印"
    if ok and bits:
        count = sum(a==b for a,b in zip(bits, recovered))
        metrics.append(metric("匹配位数", f"{count} / 16"))
        summary += "，消息完整恢复" if count==16 else f"，有 {16-count} 位不匹配"
        result["matched_bits"] = count
    if mode=="embed":
        metrics.append(metric("嵌入 SNR", f"{result['snr_db']:.2f} dB"))
    result["windows"] = [dict(score=s, bits=binary(l > 0) if s > m.threshold else None)
                         for s, l in zip(scores[0].tolist(),logits[0])]
    how = ("音频不足 3 秒，使用整段判决，可靠性可能下降。" if x.shape[-1]<BLOCK else
           f"采用 {len(values)} 个完整的 3 秒窗，对分数和每位的原始输出分别取均值。")
    if x.shape[-1]>BLOCK and x.shape[-1]%BLOCK:
        how += "末尾不足一窗的部分仅保留在音频中。"
    if mode=="embed":
        how += "嵌入前峰值归一到 0.95，SNR 包含载体重建误差。"
    if not ok:
        how += "未过阈值，不将候选比特作为有效消息。"
    result.update(decoded_bits=recovered,detected=ok,metrics=metrics,score=score.item(),
                  summary=summary, note=how,
                  chart=dict(title="各时间窗检出分数", labels=[f"窗{i+1}" for i in range(len(values))],
                             series=[dict(name="分数",values=values)],unit=""))
    return result,files


def run_private(upload, form):
    depth = form.get("depth","4")
    if depth not in ("4","5","6"):
        raise InvalidInput("量化位数可选 4、5 或 6。")
    depth = int(depth)
    x = read_audio(upload,16000)
    k, vq, a, b = encode_private(x,DEVICE,depth)
    code = f"{k:0{depth}b}"
    payload = dict(algorithm="PORCUPINE", bits=depth, index=k, code=code, codebook="r1")
    files = [data_file("量化码字","code.json",json.dumps(payload,indent=2).encode())]
    return dict(method="porcupine",mode="quantize",depth=depth,index=k,vq_index=vq,code=code,
                duration_s=round(x.shape[-1]/16000,5),detected=None,original_bits=None,decoded_bits=None,
                summary=f"生成 {depth} 位量化码字 {code}",
                note="索引从 0 开始。下图为独立测试集的计数，使用第 1 套码本。两种码本的编号各自独立。"
                     "单次命中不能证明匿名性，导出的码字不包含原始声纹向量。"
                     + ("4 位码本有 14 个不同中心，索引 13、14、15 同点，并列时选 13。" if depth==4 else ""),
                metrics=[metric("量化码字",code),metric("归一化索引",k),
                         metric("普通 VQ 索引",vq),metric("码本容量",2**depth)],
                chart=dict(title=f"独立测试集的码字分布（{sum(a):,} 人）",
                           labels=[str(i) for i in range(len(a))],unit="人",
                           series=[dict(name="普通 VQ",values=a),dict(name="归一化 SFVQ",values=b)])), files


@app.post("/api/run")
def run():
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify(error="请从实验台页面提交。"), 403
    return infer(request.files.get("file"), request.form)


def infer(upload, form, format_result=None):
    method = form.get("method")
    if method not in ("latent","porcupine"):
        return jsonify(error="请选择有效的实验项目。"),400
    if missing():
        return jsonify(error="模型文件缺失，请按 README 恢复权重。"),503
    if not guard.acquire(blocking=False):
        return jsonify(error="已有实验正在运行，请稍后重试。"),429
    start = perf_counter()
    try:
        with torch.inference_mode():
            handler = run_latent if method=="latent" else run_private
            result, files = handler(upload,form)
        result.update(elapsed=round(perf_counter()-start,3),device=DEVICE.type.upper())
        raw = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False).encode()
        files.append(data_file("实验数据",method+".json",raw))
        if format_result is not None:
            return format_result(result, files)
        return jsonify(**result,files=files)
    except RequestEntityTooLarge:
        raise
    except InvalidInput as e:
        return jsonify(error=str(e)),400
    except Exception:
        app.logger.exception("Inference failed")
        return jsonify(error="推理失败，请检查模型、运行环境和可用内存。"),500
    finally:
        guard.release()


attach(app, infer)


if __name__ == "__main__":
    from waitress import serve
    cli = argparse.ArgumentParser()
    cli.add_argument("--port",type=int,default=8765)
    cli.add_argument("--host",default="127.0.0.1")
    args = cli.parse_args()
    print(f"语音内容保护实验台  http://{args.host}:{args.port}  {DEVICE.type.upper()}",flush=True)
    serve(app, host=args.host, port=args.port, threads=4, max_request_body_size=13*1024*1024,
          inbuf_overflow=14*1024*1024, connection_limit=16)
