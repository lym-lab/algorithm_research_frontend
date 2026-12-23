"""Run with the MaskMark Python environment. No model weights or network are required."""
import io
import json
from pathlib import Path
import shutil
import sys
import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'algorithms/group_a073_maskmark'), str(ROOT / 'scripts')]
from maskmark.infer import MaskMarkInference, RATE, load_audio
from maskmark.transforms import EvalTransformSuite
from studio_transforms import draw_plan, install_transforms

SAMPLE = (ROOT / 'public/samples/group_a073_maskmark/input.wav').read_bytes()
LIMIT = 25 * 1024 * 1024


def test_sampler_matches_training_and_rng_state():
    channel = EvalTransformSuite().channel
    counts = set()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9073)
        for _ in range(1024):
            before = torch.get_rng_state()
            report = draw_plan(channel)
            end = torch.get_rng_state()
            candidates = report['candidates']
            assert len(candidates) == len(set(candidates)) == 3
            assert set(candidates).issubset(channel.names)
            torch.set_rng_state(before)
            assert candidates == [channel.names[i] for i in torch.randperm(8).tolist()[:3]]
            torch.set_rng_state(before)
            assert channel.sample() == report['applied']
            assert torch.equal(end, torch.get_rng_state())
            counts.add(len(report['applied']))
    assert counts == {0, 1, 2, 3}


def test_audio_matches_report_and_training_for_all_transforms():
    app = FastAPI()
    engine = SimpleNamespace(device='cpu', suite=EvalTransformSuite())
    channel = engine.suite.channel
    install_transforms(app, engine, threading.Lock(), LIMIT)
    source, rate = load_audio(SAMPLE)
    assert rate == RATE
    seen, counts = set(), set()
    with torch.random.fork_rng(devices=[]), TestClient(app) as client:
        cfg = client.get('/studio/transforms').json()
        assert cfg == {'names': list(channel.names), 'count': 3, 'probability': .25,
                       'conditions': list(engine.suite.names + engine.suite.optional)}
        for seed in range(1000):
            torch.manual_seed(seed)
            plan = draw_plan(channel)
            used = plan['applied']
            if len(used) in counts and set(used).issubset(seen):
                continue
            expected = channel(source[None], plan=used)[0].numpy()
            torch.manual_seed(seed)
            response = client.post('/studio/transform', files={'audio': ('sample.wav', SAMPLE, 'audio/wav')})
            assert response.status_code == 200
            assert json.loads(response.headers['x-maskmark-plan']) == plan
            if not used:
                assert response.content == SAMPLE
            got, sr = sf.read(io.BytesIO(response.content), dtype='float32')
            assert sr == RATE and got.shape == source.shape
            np.testing.assert_allclose(got, expected, atol=2e-6)
            seen.update(used)
            counts.add(len(used))
            if seen == set(channel.names) and counts == {0, 1, 2, 3}:
                break
        assert seen == set(channel.names)
        assert counts == {0, 1, 2, 3}
        assert client.post('/studio/transform', files={'audio': ('empty.wav', b'', 'audio/wav')}).status_code == 400


def test_experiment_matches_eval_one_condition_at_a_time():
    # Only the transform suite is needed for attack(), so do not load model weights.
    engine = MaskMarkInference.__new__(MaskMarkInference)
    engine.device = 'cpu'
    engine.suite = EvalTransformSuite()
    app = FastAPI()
    install_transforms(app, engine, threading.Lock(), LIMIT)
    source, rate = load_audio(SAMPLE)
    assert rate == RATE
    files = {'audio': ('sample.wav', SAMPLE, 'audio/wav')}
    with torch.random.fork_rng(devices=[]), TestClient(app) as client:
        config = client.get('/studio/transforms').json()
        conditions = config['conditions']
        assert len(set(conditions)) == len(conditions) == 18
        assert len(set(conditions) - set(config['names']) - {'clean'}) == 9
        for name in conditions:
            data = {'mode': 'experiment', 'condition': name}
            torch.manual_seed(73)
            response = client.post('/studio/transform', files=files, data=data)
            if name in engine.suite.optional and not shutil.which('ffmpeg'):
                assert response.status_code == 503
                continue
            assert response.status_code == 200, name
            assert json.loads(response.headers['x-maskmark-plan']) == {
                **data, 'applied': [] if name == 'clean' else [name]}
            if name == 'clean':
                assert response.content == SAMPLE
            got, sr = sf.read(io.BytesIO(response.content), dtype='float32')
            assert sr == RATE
            torch.manual_seed(73)
            expected = engine.attack(source, name).numpy()
            np.testing.assert_allclose(got, expected, atol=2e-6, err_msg=name)
        for mode, condition in [('experiment', ''), ('experiment', 'noise,mp3'), ('experiment', 'unknown'),
                                ('training', 'lowpass'), ('unknown', 'mp3')]:
            assert client.post('/studio/transform', files=files, data={
                'mode': mode, 'condition': condition}).status_code == 400


def test_failed_codec_cannot_report_success(monkeypatch):
    engine = SimpleNamespace(suite=EvalTransformSuite())

    def unavailable(*args):
        raise FileNotFoundError('ffmpeg')

    monkeypatch.setattr(engine, 'attack', unavailable, raising=False)
    app = FastAPI()
    install_transforms(app, engine, threading.Lock(), LIMIT)
    with TestClient(app) as client:
        result = client.post('/studio/transform', files={'audio': ('a.wav', SAMPLE, 'audio/wav')},
                             data={'mode': 'experiment', 'condition': 'mp3'})
        assert result.status_code == 503 and 'FFmpeg' in result.json()['detail']
        assert 'x-maskmark-plan' not in result.headers
