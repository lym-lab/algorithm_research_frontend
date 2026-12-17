"""Single-user localhost adapter for the course frontend."""
import io
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

from flask import Flask, request, send_file
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from src.acoustic import warping
from src import models
from importlib.util import find_spec

STUDIO = False
MODEL_ERROR = None

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 11 * 1024**2
LEVELS = {'light': (.3, .4), 'standard': (.5, .6), 'strong': (.7, .8)}
RESULTS = {}
LOCK = threading.Lock()
BUSY = threading.Lock()
ORIGINS = {f'http://{host}:{port}' for host in ('localhost', '127.0.0.1')
           for port in (5173, 4173, 4175)}


@app.before_request
def check_origin():
    if request.origin and request.origin not in ORIGINS:
        return {'error': '请使用本机 5173 或 4173 端口访问平台'}, 403


@app.after_request
def headers(response):
    if request.origin in ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = request.origin
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        response.vary.add('Origin')
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.errorhandler(413)
def too_large(_):
    return {'error': '文件超过大小限制'}, 413


def expire(token):
    with LOCK:
        RESULTS.pop(token, None)


@app.get('/results/<token>/<name>')
def result(token, name):
    with LOCK:
        entry = RESULTS.get(token, {}).get(name)
    if not entry or time.monotonic() >= entry[0]:
        return {'error': '结果不存在或已过期'}, 404
    return send_file(io.BytesIO(entry[1]), mimetype=entry[2],
                     download_name=entry[3], as_attachment=name == "encrypted.mp3", conditional=True)


def decode(file):
    raw = file.read(10 * 1024**2 + 1)
    if len(raw) > 10 * 1024**2:
        raise ValueError
    with sf.SoundFile(io.BytesIO(raw)) as f:
        sr = f.samplerate
        if (f.format not in ('WAV', 'WAVEX') or f.channels not in (1, 2)
                or not 8000 <= sr <= 96000 or not .25 <= f.frames / sr <= 15):
            raise ValueError
        x = f.read(dtype='float32', always_2d=True).mean(axis=1)
    if not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-6:
        raise ValueError
    g = math.gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g)


def wav_bytes(y):
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format='WAV', subtype='PCM_16')
    return buf.getvalue()


def parse_ranges(raw, duration):
    if not isinstance(raw, str) or len(raw) > 160:
        raise ValueError
    if not raw.strip():
        return []
    result = []
    for pair in raw.replace('，', ',').split(','):
        left, right = map(float, pair.split('-'))
        if not 0 <= left < right <= duration:
            raise ValueError
        result.append((left, right))
    return result


def process(x, mode, level, demo, ranges):
    rng = np.random.default_rng(42 if demo else None)
    if mode == 'voice':
        y, _ = warping.protect(x, dist_range=LEVELS[level], rng=rng)
        y *= .98 / max(.98, float(np.max(np.abs(y))))
        return '声纹保护（未隐藏语义）', [(wav_bytes(y), 'audio/wav', 'voice.wav', '声纹保护')]
    os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / 'data/hf-cache'))
    from src import pipeline
    with models.INFERENCE:
        bundle = pipeline.protect(x, device=models.device(), dist_range=LEVELS[level], rng=rng)
    for start, stop in ranges:
        bundle['ann'].add_manual('', start, stop)
    with tempfile.TemporaryDirectory() as folder:
        pipeline.publish(bundle, folder)
        data = Path(pipeline.listen(bundle, 'public')).read_bytes()
        files = [(data, 'audio/mpeg', 'public.mp3', '公开听众')]
        note = f"共保护 {len(bundle['spans'])} 段，含手动补充 {len(ranges)} 处。"
        if mode == 'lab':
            from showcase import compare
            files.extend(compare(x, bundle, data))
            note += '下方包含可辨识的恢复音频，仅供上传者本地对比。'
        return note, files


def store_files(files):
    artifacts = []
    group = secrets.token_urlsafe(24)
    payload = {}
    for data, mime, name, label in files:
        kind = 'json' if mime == 'application/json' else mime.split('/')[0]
        payload[name] = (time.monotonic() + 600, data, mime, name)
        artifacts.append(dict(kind=kind, label=label, filename=name,
                              url=f'/results/{group}/{name}'))
    with LOCK:
        if len(RESULTS) >= 32:
            RESULTS.pop(next(iter(RESULTS)))
        RESULTS[group] = payload
    timer = threading.Timer(600, expire, args=(group,))
    timer.daemon = True
    timer.start()
    return artifacts


def readiness():
    from src.ffmpeg_util import find_ffmpeg, _has_lame
    try:
        encoder = _has_lame(find_ffmpeg())
    except (OSError, RuntimeError):
        encoder = False
    missing = [n for n in ('torch', 'transformers', 'Crypto', 'PIL') if find_spec(n) is None]
    weights = {label: models.present(name) for label, name in (
        ('speech', models.SPEECH), ('entities', models.ENTITIES))}
    problem = MODEL_ERROR
    if missing:
        problem = "缺少完整环境依赖，请按 README 安装。"
    elif not all(weights.values()):
        problem = "模型文件不完整，请运行 prepare_models.py 导入权重。"
    elif not encoder:
        problem = "未检测到具有 MP3 编码能力的 ffmpeg。"
    return dict(weights=weights, encoder=encoder, full=not problem, detail=problem,
                studio=STUDIO, device=models.device() if models.device.cache_info().currsize else None)


@app.get('/health')
def health():
    return readiness()


@app.post('/process')
def submit():
    if request.form.get('method_id') != 'speechguard' or 'audio' not in request.files:
        return {'error': '请检查方法 ID 和 audio 文件'}, 400
    try:
        p = json.loads(request.form.get('parameters', ''))
        if (not isinstance(p, dict) or set(p) - {'ranges'} != {'mode', 'level', 'demo'}
                or p['mode'] not in ('voice', 'full', 'lab') or p['level'] not in LEVELS
                or type(p['demo']) is not bool):
            raise ValueError
    except (ValueError, TypeError):
        return {'error': '请检查模式、强度与复现开关'}, 400
    if not BUSY.acquire(blocking=False):
        return {'error': '已有任务运行中，请稍后重试'}, 429
    try:
        try:
            x = decode(request.files['audio'])
        except (ValueError, RuntimeError, OSError):
            return {'error': '请上传非静音 WAV，单声道或双声道，0.25–15 秒，8–96 kHz，最多 10 MiB'}, 400
        try:
            p['ranges'] = parse_ranges(p.get('ranges', ''), len(x) / 16000)
            if p['ranges'] and p['mode'] == 'voice':
                return {'error': '添加时间区间需要选择内容保护或分角色演示'}, 400
        except (ValueError, TypeError):
            return {'error': '请填写音频时长内的秒数区间，例如 0.2-0.6,1.1-1.5'}, 400
        try:
            if p['mode'] != 'voice':
                status = readiness()
                if not status['full']:
                    return {'error': status['detail'] + ' 仍可选择免模型声纹保护。'}, 503
            label, files = process(x, **p)
        except Exception:
            app.logger.exception('SpeechGuard processing failed')
            return {'error': '处理失败，请检查服务日志。完整模式需安装模型依赖、权重与 ffmpeg。'}, 503
        return {'message': label, 'artifacts': store_files(files)}
    finally:
        BUSY.release()


def launch_studio():
    global STUDIO, MODEL_ERROR
    models.local_ui()
    status = readiness()
    if not status['full']:
        print(status['detail'], flush=True)
        return
    try:
        from src.content.transcribe import load_transcriber
        from src.content.ner import load_ner
        with models.INFERENCE:
            load_transcriber(models.device())
            load_ner(models.device())
    except Exception:
        MODEL_ERROR = "模型加载失败，请运行 prepare_models.py 校验权重并检查终端日志。"
        app.logger.exception(MODEL_ERROR)
        return
    try:
        from app.main import build_ui
        demo = build_ui()
        demo.launch(show_error=True, server_name='127.0.0.1', server_port=7862,
                            prevent_thread_lock=True, share=False, inbrowser=False)
        STUDIO = True
    except Exception:
        app.logger.exception("Gradio launch failed. Platform API remains available.")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--studio', action='store_true')
    args = parser.parse_args()
    if args.studio:
        launch_studio()
    app.run(host='127.0.0.1', port=8769, debug=False, use_reloader=False)
