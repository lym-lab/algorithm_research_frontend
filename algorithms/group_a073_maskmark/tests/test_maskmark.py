from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import wave
from dataclasses import replace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maskmark import KeyPool, MaskMarkSystem, load_config, matching_score
from maskmark.dataset import SpeechWatermarkDataset, SyntheticSpeechDataset
from maskmark.infer import MaskMarkInference
from maskmark.losses import AutoClip, GradientBalancer, GradScaler, MultiResolutionSTFTLoss
from maskmark.stft import STFT, normalize_energy, phase_shift, resample
from maskmark.transforms import DifferentiableChannelSimulation, EvalTransformSuite
from scripts.train import Trainer, calibrate, run


@pytest.fixture(scope='module', autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(73)


def test_load_config_resolves_section_classes(tmp_path):
    path = tmp_path / 'sections.yaml'
    path.write_text('training: {betas: [0.8, 0.99], noise_root: null}\ninference: {key_id: 3}\n')
    cfg = load_config(path)
    assert cfg.training.betas == (0.8, 0.99) and cfg.training.noise_root is None
    assert cfg.inference.key_id == 3 and cfg.stft.sample_rate == 48000


def test_configs(tmp_path):
    train = load_config(ROOT / 'configs/huawei_t4.yaml').training
    assert train.micro_batch_size * train.grad_accum_steps == 64
    assert train.lr == 2e-4 and train.betas == (0.9, 0.999)
    path = tmp_path / 'invalid.yaml'
    path.write_text('training: {grad_accum_steps: 0}')
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize('length', [1, 400, 48000, 96000, 96017])
def test_stft(length):
    transform = STFT()
    audio = torch.randn(2, length)
    with torch.autocast('cpu'):
        spectrum = transform(audio)
        output = transform.inverse(spectrum, length)
    assert spectrum.shape == (2, 513, length // 512 + 1)
    assert output.dtype == torch.float32
    torch.testing.assert_close(audio, output, atol=2e-6, rtol=1e-5)


def test_preprocessing():
    audio = torch.randn(2, 16000)
    assert resample(audio, 16000).shape == (2, 48000)
    assert resample(audio, 48000, 16000).shape == (2, 5333)
    torch.testing.assert_close(normalize_energy(audio).square().mean(-1).sqrt(),
                               torch.full((2,), 10 ** (-24 / 20)))
    assert normalize_energy(torch.zeros_like(audio)).count_nonzero() == 0
    torch.testing.assert_close(phase_shift(audio, math.pi), -audio, atol=4e-6, rtol=1e-5)


@pytest.mark.parametrize('extension', ['.json', '.pt'])
def test_keys(tmp_path, extension):
    pool = KeyPool()
    assert torch.equal(pool.keys, KeyPool().keys)
    assert not torch.equal(pool.keys, KeyPool(74).keys)
    path = tmp_path / ('keys' + extension)
    pool.save(path)
    assert torch.equal(pool.keys, KeyPool.load(path).keys)
    with pytest.raises(ValueError):
        pool.lookup(-1)
    with pytest.raises(ValueError):
        KeyPool(keys=torch.zeros(64, 512))
    keys = pool.lookup(torch.tensor([2, 3]))
    logits = torch.stack((1 - 2 * keys, keys * 2 - 1), -1)
    assert matching_score(logits, keys, False).tolist() == [[0, 1], [0, 1]]
    assert matching_score(logits, keys).tolist() == [1, 1]


@torch.no_grad()
def test_models():
    model = MaskMarkSystem().eval()
    assert [sum(param.numel() for param in module.parameters()) for module in model.children()] == [14319201, 5138400]
    assert model.embedder.output.weight.std().item() == pytest.approx(0.01, rel=0.01)
    key = KeyPool().keys[:1]
    for length, windows in [(100, 1), (48000, 1), (96000, 2), (240000, 4)]:
        clean = torch.randn(1, length) * 0.05
        marked, mask = model.embedder(clean, key, return_mask=True)
        assert marked.shape == clean.shape
        assert mask.shape == (1, length // 512 + 1, 513)
        assert mask.min() >= 1e-5 and (mask - 1).abs().mean() < 0.2
        magnitude = model.detector.stft(marked).abs()[:, None]
        logits = model.detector(magnitude)
        assert logits.shape == (1, 512, windows)
        torch.testing.assert_close(logits, model.detector(marked))
    assert not model.embedder(torch.zeros(1, 1024), key).any()


@pytest.mark.parametrize('name', DifferentiableChannelSimulation.names)
def test_gradients(name):
    audio = torch.randn(2, 16001, requires_grad=True)
    channel = DifferentiableChannelSimulation()
    with torch.autocast('cpu'):
        output = channel.transform(audio, name)
    assert output.shape == audio.shape and output.dtype == torch.float32
    assert not torch.equal(output, audio)
    gradient, = torch.autograd.grad(output.square().mean(), audio)
    assert torch.isfinite(gradient).all() and gradient.norm() > 0


def test_banks_and_sampling():
    channel = DifferentiableChannelSimulation(noise_bank=torch.randn(2, 800), rir_bank=torch.eye(1, 64))
    audio = torch.randn(2, 4800)
    noise = channel(audio, ['noise']) - audio
    snr = 20 * torch.log10(audio.norm(dim=1) / noise.norm(dim=1))
    assert ((snr >= 20) & (snr <= 35)).all()
    torch.testing.assert_close(channel(audio, ['reverb']), audio)
    channel.config = replace(channel.config, probability=1)
    assert len(set(channel.sample())) == 3
    channel.config = replace(channel.config, probability=0)
    assert torch.equal(channel(audio), audio)


@pytest.mark.parametrize('name', EvalTransformSuite.names + EvalTransformSuite.optional)
def test_evaluation(name):
    if name in EvalTransformSuite.optional and not shutil.which('ffmpeg'):
        pytest.skip('Optional ffmpeg not installed')
    audio = normalize_energy(torch.randn(1, 48000))
    result = EvalTransformSuite()(audio, name)
    assert result.size(0) == 1 and result.numel() and torch.isfinite(result).all()
    if name not in ('stretch', 'silence'):
        assert result.shape == audio.shape


def test_spectral_loss():
    loss = MultiResolutionSTFTLoss()
    clean = torch.randn(2, 8192)
    assert loss(clean, clean).item() == 0
    marked = (clean * 0.8).requires_grad_()
    with torch.autocast('cpu'):
        value = loss(marked, clean)
    assert value.dtype == torch.float32 and value > 0
    value.backward()
    assert torch.isfinite(marked.grad).all() and marked.grad.norm() > 0


def test_balancer_accumulation():
    balancer = GradientBalancer()
    scaler = GradScaler(enabled=False)
    carrier = torch.tensor([[1., 2.]], requires_grad=True)
    detector = torch.tensor(3., requires_grad=True)
    for _ in range(2):
        marked = carrier * 2
        proxy = marked.detach().requires_grad_()
        balancer.backward(marked, proxy, marked[0, 0], detector * proxy[0, 1], scaler, 2)
    torch.testing.assert_close(carrier.grad, torch.tensor([[200., 2.]]) / 101)
    assert detector.grad.item() == 4


def test_autoclip():
    parameter = torch.nn.Parameter(torch.zeros(1))
    clip = AutoClip()
    for norm in (1., 11.):
        parameter.grad = torch.tensor([norm])
        threshold = clip([parameter])
    assert threshold == pytest.approx(2.)
    assert parameter.grad.norm().item() == pytest.approx(2.)


def test_splits_and_synthetic(tmp_path):
    for index in range(6):
        folder = tmp_path / f'p{index}'
        folder.mkdir()
        with wave.open(str(folder / 'speech.wav'), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
            stream.writeframes(torch.randint(-1000, 1000, (48000,), dtype=torch.int16).numpy().tobytes())
    train, val, test = [SpeechWatermarkDataset(tmp_path, split) for split in ('train', 'val', 'test')]
    assert not train.speakers & val.speakers and not (train.speakers | val.speakers) & test.speakers
    assert torch.equal(val[0], val[0]) and train[0].shape == (96000,)
    assert not torch.equal(train[0], train[0])
    assert torch.equal(train[0, 5], train[0, 5])
    synthetic = SyntheticSpeechDataset()
    assert torch.equal(synthetic[0], synthetic[0]) and not torch.equal(synthetic[0], synthetic[1])


def test_threshold_ties():
    negatives = torch.tensor([0.75, 0.75] + [0.5] * 98)
    assert (negatives >= calibrate(negatives)).sum() == 0
    negatives[0] = 0.8
    assert (negatives >= calibrate(negatives)).sum() == 1


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_training_step(device):
    trainer = Trainer(load_config(ROOT / 'configs/local_smoke.yaml'), torch.device(device))
    weights = [trainer.model.embedder.output.weight, trainer.model.detector.head.weight]
    before = [weight.detach().clone() for weight in weights]
    stats = trainer.micro_step(normalize_energy(torch.randn(2, 24000, device=device)), trainer.keys[:2], ['noise'])
    assert torch.isfinite(stats).all()
    assert all(weight.grad.norm() > 0 for weight in weights)
    assert trainer.update()
    assert all(not torch.equal(current, old) for current, old in zip(weights, before))


def test_spec_weight_schedule():
    trainer = Trainer(load_config(ROOT / 'configs/huawei_t4.yaml'), torch.device('cpu'))
    steps = (0, 2000, 2001, 6000, 10000, 70000)
    assert [trainer.spec_weight(step) for step in steps] == pytest.approx(
        [0.01, 0.01, 0.010003125, 0.0225, 0.035, 0.035])


@torch.no_grad()
def test_custom_detector_windows():
    config = load_config(ROOT / 'configs/local_smoke.yaml')
    settings = replace(config.detector, channels=(4,) * 7, window_frames=6, stride_frames=3)
    detector = MaskMarkSystem(replace(config, detector=settings)).detector.eval()
    for frames in (1, 48, 64, 65, 188):
        width = (frames + 7) // 8
        windows = 1 + max(0, width - settings.window_frames) // settings.stride_frames
        assert detector(torch.rand(1, 1, 513, frames)).shape == (1, 512, windows)


def test_full_window_gradients():
    detector = MaskMarkSystem().detector.eval()
    magnitude = torch.rand(1, 1, 513, 188, requires_grad=True)
    logits = detector(magnitude)
    gradient, = torch.autograd.grad(logits.square().mean(), magnitude)
    assert (gradient.abs().sum(dim=(0, 1, 2)) > 0).all()


def test_resume_matches_uninterrupted(tmp_path):
    config = load_config(ROOT / 'configs/local_smoke.yaml')
    config = replace(config,
                     embedder=replace(config.embedder, layers=1, d_model=24, ffn_dim=32,
                                      conv_dim=16, attention_dim=12),
                     detector=replace(config.detector, channels=(4,) * 7),
                     training=replace(config.training, output=str(tmp_path), steps=1,
                                      validate_every=1, val_samples=2, grad_accum_steps=2,
                                      spec_warmup_steps=1, spec_ramp_steps=2, spec_weight_end=0.035))
    device = torch.device('cpu')
    run(config, device)
    checkpoint = tmp_path / 'last.pt'
    inference = MaskMarkInference(checkpoint)
    assert inference.config == config
    assert inference.calibrated_threshold is not None
    config = replace(config, training=replace(config.training, steps=2))
    run(config, device, checkpoint)
    reference = tmp_path / 'reference'
    run(replace(config, training=replace(config.training, output=str(reference))), device)
    resumed = torch.load(checkpoint, weights_only=True)
    expected = torch.load(reference / 'last.pt', weights_only=True)
    assert resumed['step'] == 2 and len(resumed['history']) == 2
    torch.testing.assert_close(resumed['model'], expected['model'])
    rows = json.loads((tmp_path / 'metrics.json').read_text())
    with (tmp_path / 'metrics.csv').open(newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    for history in (rows, csv_rows):
        assert [float(row['spec_weight']) for row in history] == pytest.approx([0.01, 0.0225])
    for name in ('metrics.csv', 'metrics.json'):
        assert (tmp_path / name).read_bytes() == (reference / name).read_bytes()
