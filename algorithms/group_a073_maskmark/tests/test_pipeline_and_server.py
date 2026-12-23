from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from matplotlib.image import imread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maskmark import load_config
from maskmark.dataset import SyntheticSpeechDataset
from maskmark.infer import RATE, MaskMarkInference, load_audio
from maskmark.visualize import plot_robustness_bars, plot_roc_and_scores, plot_sample_analysis, roc
from scripts.train import run


@pytest.fixture(scope='module')
def engine():
    torch.set_num_threads(4)
    return MaskMarkInference()


@pytest.mark.parametrize('length,windows', [(48000, 1), (96000, 2), (158400, 3), (240000, 4)])
def test_inference(engine, length, windows):
    audio = torch.randn(length) * .03
    result = engine.embed(audio, RATE, 11)
    assert result['waveform'].shape == audio.shape
    assert result['mask'].shape == result['clean_mag'].shape == result['wm_mag'].shape == (length // 512 + 1, 513)
    known = engine.detect(result['waveform'], RATE, 11)
    assert len(known['window_scores']) == windows
    assert known['score'] == max(known['window_scores'])
    assert known['detected'] == (known['score'] >= .62)
    assert known['ber'] == sum(a != b for a, b in zip(known['target_bits'], known['pred_bits'])) / 512
    best = engine.detect(result['waveform'], RATE)
    assert 0 <= best['best_key_id'] < 64 and best['best_score'] >= known['score']
    assert engine.detect(result['waveform'], RATE, best['best_key_id'])['score'] == best['best_score']


def test_plots_and_attack(engine, tmp_path):
    audio = SyntheticSpeechDataset()[0]
    result = engine.process(audio, RATE, attack_type='lowpass')
    assert not torch.equal(result['wm_wav'], result['waveform'])
    report = result['report']
    assert report['pred_bits'] == engine.detect(result['waveform'], RATE, 0)['pred_bits']
    plot_sample_analysis(tmp_path / 'analysis.png', audio, result['wm_wav'], RATE, result['mask'],
                         report['target_bits'], report['pred_bits'], report)
    assert roc([.8, .6], [.6, .5])[2] == .875
    plot_roc_and_scores(tmp_path / 'roc.png', [.8, .6], [.6, .5], .62, 'Test')
    plot_robustness_bars(tmp_path / 'bars.png', dict(clean=.9, pitch=.75, eq=.5), 'Test')
    for name in ('analysis', 'roc', 'bars'):
        assert imread(tmp_path / f'{name}.png').std() > .01


def test_checkpoint(tmp_path):
    cfg = load_config(ROOT / 'configs/local_smoke.yaml')
    cfg = replace(cfg, training=replace(cfg.training, output=str(tmp_path), steps=1, val_samples=2),
                  detector=replace(cfg.detector, channels=(4,) * 7),
                  embedder=replace(cfg.embedder, layers=1, d_model=24, ffn_dim=32, conv_dim=16, attention_dim=12))
    run(cfg, torch.device('cpu'), milestone_every=1)
    assert (tmp_path / 'step_000001.pt').is_file()
    engine = MaskMarkInference(tmp_path / 'best.pt')
    assert engine.checkpoint_loaded and engine.config == cfg
    assert engine.calibrated_threshold == json.loads((tmp_path / 'metrics.json').read_text())[0]['threshold']
    result = engine.embed(torch.randn(16000, 2), 16000, 3, restore_rate=True)
    assert len(result['waveform']) == 16000 and len(result['wm_wav']) == RATE


def test_demo(tmp_path):
    subprocess.run([sys.executable, 'scripts/eval.py', '--synthetic-demo', '--num-samples', '8',
                    '--output-dir', str(tmp_path)], cwd=ROOT, check=True)
    report = json.loads((tmp_path / 'eval_report.json').read_text())
    assert report['num_samples'] == 8 and not report['checkpoint_loaded']
    assert all(row['fpr'] == 0 and 0 <= row['auc'] <= 1 for row in report['results'].values())
    for name in ('eval_summary.csv', 'roc_clean.png', 'robustness_bars.png'):
        assert (tmp_path / name).stat().st_size > 100


@pytest.fixture
def client(tmp_path, monkeypatch, engine):
    from server import app
    monkeypatch.setattr(app, 'WORK', tmp_path)
    monkeypatch.setattr(app, 'engine', engine)
    with TestClient(app.app, headers={'Origin': 'https://example.org'}) as session:
        yield session


def post(client, params, method='group_a073_maskmark', data=None):
    if data is None:
        stream = io.BytesIO()
        sf.write(stream, SyntheticSpeechDataset()[0].numpy(), RATE, format='WAV')
        data = stream.getvalue()
    return client.post('/process', data={'method_id': method, 'parameters': params},
                       files={'audio': ('input.wav', data, 'audio/wav')})


@pytest.mark.parametrize('mode', ['embed', 'detect', 'embed_and_verify'])
def test_server(client, mode, tmp_path):
    health = client.get('/health').json()
    assert health['status'] == 'ok' and not health['checkpoint_loaded']
    response = post(client, json.dumps(dict(mode=mode)))
    assert response.status_code == 200 and response.headers['access-control-allow-origin'] == '*'
    artifacts = response.json()['artifacts']
    assert [a['kind'] for a in artifacts] == ['audio', 'image', 'json']
    for artifact in artifacts:
        result = client.get(artifact['url'])
        assert result.status_code == 200 and result.headers['access-control-allow-origin'] == '*'
        if artifact['kind'] == 'audio':
            assert load_audio(result.content)[1] == RATE
        elif artifact['kind'] == 'image':
            assert result.content.startswith(b'\x89PNG')
        else:
            assert result.json()['mode'] == mode and ('score' in result.json()) == (mode != 'embed')
    assert client.get('/files/%2e%2e/report.json').status_code == 404
    os.utime(next(tmp_path.glob('*/report.json')), (1, 1))
    assert client.get(artifacts[0]['url']).status_code == 404


def test_errors(client):
    for response in [post(client, '{}', method='bad'), post(client, '{'), post(client, '[]'),
                     post(client, '{"key_id":64}'), post(client, '{"key_id":true}'),
                     post(client, '{"threshold":0.4}'), post(client, '{"mode":"bad"}'),
                     post(client, '{"attack_type":"bad"}'), post(client, '{}', data=b'bad'),
                     post(client, '{}', data=b''), client.post('/process')]:
        assert 400 <= response.status_code < 500 and list(response.json()) == ['error']

def test_upload_limit(client, monkeypatch):
    from server import app
    assert app.LIMIT == 25 * 1024 * 1024
    monkeypatch.setattr(app, 'LIMIT', 1024)
    response = post(client, '{}', data=b'x' * 1025)
    assert response.status_code == 413 and 'error' in response.json()


def test_long_clip(engine):
    audio = torch.randn(16 * RATE + 17) * .02
    result = engine.embed(audio, RATE, 0)
    assert len(result['waveform']) == len(audio)
    assert result['mask'].shape == (len(audio) // 512 + 1, 513)
    assert len(engine.detect(audio, RATE, 0)['window_scores']) == 15
