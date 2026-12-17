"""Owner-only comparison files. No keys or verbatim transcript in reports."""
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft, resample_poly
from PIL import Image

from src import pipeline


def spectrum(samples):
    _, _, z = stft(samples, 16000, nperseg=512, noverlap=432)
    db = 20 * np.log10(np.maximum(np.abs(z[::-1]), 1e-6))
    colors = np.array([[12, 35, 40], [23, 70, 75], [50, 136, 124],
                       [155, 213, 156], [250, 226, 140], [255, 252, 218]])
    rgb = np.stack([np.interp(db, np.linspace(-85, -10, 6), c)
                    for c in colors.T], axis=-1)
    return Image.fromarray(rgb.astype('uint8')).resize((1100, 144))


def compare(x, bundle, public):
    duration = len(x) / 16000
    masks = [(round(fs * .036, 3), round(min(duration, (fe+1)*.036), 3))
             for fs, fe in bundle['spans']]
    voice = pipeline._to_float(bundle['prot_pcm'])
    # Keep unprotected audio untouched. Attenuate only ciphertext samples for listening.
    masked = pipeline._to_float(bundle['wav']).copy()
    for start, end in bundle['spans']:
        masked[start*576:(end+1)*576] *= 0.045
    encrypted = Path(bundle['paths']['mp3_enc']).read_bytes()
    from src.content.mp3_crypto import decrypt_mp3
    if decrypt_mp3(encrypted, bundle['mp3']['ranges'], bundle['keys']) != bundle['mp3']['data']:
        raise ValueError('MP3 round trip failed')
    admin, _ = sf.read(pipeline.recover(bundle, 'admin'))
    collab, _ = sf.read(pipeline.recover(bundle, 'collab'))
    # Do not play encrypted samples as loud noise. Silence the protected region.
    for fs, fe in bundle['spans']:
        collab[fs*576:(fe+1)*576] = 0
    decoded, sr = sf.read(io.BytesIO(public))
    decoded = resample_poly(decoded, 16000, sr)[:len(x)]
    files = []
    for samples, name, label in [(voice, 'voice', '仅变声'), (masked, 'masked', '加密屏蔽 · 限幅试听'), (collab, 'collab', '合作者 · 仅恢复音色'),
                                 (admin, 'admin', '管理员 · 恢复音色和内容')]:
        buf = io.BytesIO()
        sf.write(buf, samples, 16000, format='WAV', subtype='PCM_16')
        files.append((buf.getvalue(), 'audio/wav', name+'.wav', label))
    if masks:
        files.append((encrypted, 'audio/mpeg', 'encrypted.mp3', '原始加密 MP3 · 仅下载'))
    chart = Image.new('RGB', (1100, 144*6))
    for i, y in enumerate([x, voice, masked, decoded, collab, admin]):
        chart.paste(spectrum(y), (0, i*144))
    buf = io.BytesIO()
    chart.save(buf, 'PNG')
    files.append((buf.getvalue(), 'image/png', 'spectra.png', '频谱 · 原音 / 变声 / 加密 / 公开 / 合作 / 管理'))
    report = dict(encrypted_mp3=bool(masks), cipher_preview_gain=0.045, duration=duration, masks=masks, words=len(bundle['ctc']),
                  hits=[dict(category=it.category, start=it.t0, end=it.t1)
                        for it in bundle['ann'].items if not it.deleted],
                  coverage=round(100*sum(b-a for a,b in masks)/duration, 1),
                  frame_ms=36, spectrum_db=[-85,-10], sample_rate=16000)
    files.append((json.dumps(report).encode(), 'application/json', 'report.json', '区间与覆盖率'))
    return files
