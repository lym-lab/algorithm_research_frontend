"""Training and evaluation adapter for the local MaskMark studio, independent of the course /process contract."""
import io
import json
import subprocess

import soundfile as sf
import torch
from fastapi import Form, HTTPException, Response, UploadFile

from maskmark.infer import RATE, load_audio, prepare


def draw_plan(channel):
    """Keep the three candidates for display. Training's sample() only returns the enabled subsequence."""
    ids = torch.randperm(len(channel.names))[:channel.config.count].tolist()
    candidates = [channel.names[i] for i in ids]
    applied = [name for name in candidates if torch.rand(()).item() < channel.config.probability]
    return {'candidates': candidates, 'applied': applied}


def install_transforms(app, engine, lock, limit):
    # EvalTransformSuite.forward overrides the parameters with harsher evaluation settings.
    # Its underlying channel still carries the original training configuration from the checkpoint.
    channel = engine.suite.channel
    cfg = channel.config
    if (len(channel.names), cfg.count, cfg.probability) != (8, 3, 0.25):
        raise ValueError('This studio requires a checkpoint with 8 transforms, 3 candidates and p=0.25.')

    conditions = engine.suite.names + engine.suite.optional

    @app.get('/studio/transforms')
    def describe():
        return {'names': list(channel.names), 'count': cfg.count, 'probability': cfg.probability,
                'conditions': list(conditions)}

    @app.post('/studio/transform')
    @torch.inference_mode()
    def transform(audio: UploadFile, mode: str = Form('training'), condition: str = Form('')):
        if mode == 'experiment':
            if condition not in conditions:
                raise HTTPException(400, '请选择一项有效的实验条件。')
        elif mode != 'training' or condition:
            raise HTTPException(400, '请检查变换模式及实验条件。')
        data = audio.file.read(limit + 1)
        if not data or len(data) > limit:
            raise HTTPException(413 if data else 400, '请选择不超过 25 MB 的非空音频。')
        try:
            waveform, rate = load_audio(data)
        except ValueError as exc:
            raise HTTPException(400, '无法解码输入音频，请更换文件。') from exc
        if len(waveform) * RATE < 1024 * rate:
            raise HTTPException(400, '输入音频过短，请换用一段语音。')
        if (len(waveform) * RATE + rate - 1) // rate * 4 + 128 > limit:
            raise HTTPException(413, '转为 48 kHz 后将超过 25 MB，请使用短一些的音频。')
        with lock:
            if mode == 'experiment':
                plan = {'mode': mode, 'condition': condition,
                        'applied': [] if condition == 'clean' else [condition]}
            else:
                plan = draw_plan(channel)
            if plan['applied']:
                audio48 = prepare(waveform, rate)
                if mode == 'experiment':
                    # Use exactly the same one-at-a-time conditions and parameters as scripts/eval.py.
                    try:
                        result = engine.attack(audio48, condition)
                    except (OSError, subprocess.SubprocessError) as exc:
                        raise HTTPException(503, '编解码失败，请检查 FFmpeg 是否可用并支持 MP3 和 Ogg Vorbis。') from exc
                else:
                    result = channel(audio48[None].to(engine.device), plan=plan['applied'])[0].cpu()
                if result.numel() * 4 + 128 > limit:
                    raise HTTPException(413, '变换后的音频超过 25 MB，请使用短一些的音频。')
                if result.numel() < 1024:
                    raise HTTPException(400, '变换后的语音过短，请使用更长的录音。')
                if not result.isfinite().all():
                    raise HTTPException(500, '音频变换失败，请尝试另一段语音。')
                buf = io.BytesIO()
                sf.write(buf, result.numpy(), RATE, format='WAV', subtype='FLOAT')
                data = buf.getvalue()
        # For zero enabled transforms, pass the original file through byte-for-byte.
        return Response(data, media_type='application/octet-stream', headers={
            'X-MaskMark-Plan': json.dumps(plan, separators=(',', ':')),
            'Access-Control-Expose-Headers': 'X-MaskMark-Plan',
            'Cache-Control': 'no-store',
        })
