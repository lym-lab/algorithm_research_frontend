'''Exercise default architecture, all channel gradients and fixed-batch learning.'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maskmark import load_config, matching_score
from maskmark.dataset import SyntheticSpeechDataset, _read
from maskmark.stft import normalize_energy
from scripts.train import Trainer, bit_loss


@torch.no_grad()
def check_shapes(trainer: Trainer) -> None:
    model = trainer.model.eval()
    counts = [sum(param.numel() for param in module.parameters()) for module in model.children()]
    print('Embedder / detector:', counts, flush=True)
    assert counts == [14319201, 5138400]
    for seconds, windows in ((1, 1), (2, 2), (5, 4)):
        audio = torch.randn(1, seconds * 48000, device=trainer.device) * 0.05
        marked, mask = model.embedder(audio, trainer.keys[:1], return_mask=True)
        assert marked.shape == audio.shape and torch.isfinite(marked).all()
        assert mask.shape == (1, audio.size(-1) // 512 + 1, 513)
        assert mask.min() >= 1e-5 and (mask - 1).abs().mean() < 0.2
        assert model.detector(marked).shape == (1, 512, windows)
    model.train()


def check_channel(trainer: Trainer) -> None:
    audio = torch.randn(2, 96000, device=trainer.device, requires_grad=True)
    for name in trainer.channel.names:
        with torch.autocast(audio.device.type, enabled=trainer.scaler.is_enabled()):
            output = trainer.channel.transform(audio, name)
        gradient, = torch.autograd.grad(output.square().mean(), audio)
        assert output.shape == audio.shape and output.dtype == torch.float32
        assert torch.isfinite(gradient).all() and gradient.norm() > 0, name
    print('Shape and channel checks passed', flush=True)


def overfit(trainer: Trainer, steps: int, path: Path | None) -> None:
    waveform = SyntheticSpeechDataset()[0] if path is None else _read(path, 48000, 2, 0.5)
    if waveform.abs().max() == 0:
        raise ValueError('Choose a non-silent excerpt')
    audio = normalize_energy(waveform).repeat(2, 1).to(trainer.device)
    keys = trainer.keys[:2]
    trainer.model.eval()
    with torch.no_grad():
        marked = trainer.model.embedder(audio, keys)
        snr = 20 * torch.log10(audio.norm(dim=1) / (audio - marked).norm(dim=1))
        print(f'Initial SNR (first key): {snr[0]:.2f} dB', flush=True)
    trainer.model.train()
    for step in range(1, steps + 1):
        stats = trainer.micro_step(audio, keys, [])
        trainer.update()
        trainer.step = step
        if not torch.isfinite(stats).all():
            raise FloatingPointError(f'Nonfinite loss at {step}')
        if step == 1:
            initial = stats
            initial_loss = stats[0] + trainer.spec_weight(step) * stats[1]
        if step == 1 or step % 25 == 0 or step == steps:
            print(f'{step}: BCE={stats[0]:.5f} spec={stats[1]:.5f} BER={stats[2]:.4f}', flush=True)
    trainer.model.eval()
    with torch.no_grad():
        marked, logits = trainer.model(audio, keys)
        loss = bit_loss(logits, keys) + trainer.spec_weight(trainer.step) * trainer.spectral(marked, audio)
        ber = 1 - matching_score(logits, keys, False).mean()
        print(f'Eval: loss={loss:.5f} BER={ber:.4f}')
        if not (loss < initial_loss and ber < 0.05 and ber < initial[2]):
            raise AssertionError('Overfit did not converge in evaluation mode')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--audio', type=Path)
    parser.add_argument('--steps', type=int, default=200, help='0 for shape and gradient checks only')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = load_config(ROOT / 'configs/local_smoke.yaml')
    torch.manual_seed(config.training.seed)
    trainer = Trainer(config, torch.device(args.device))
    check_shapes(trainer)
    check_channel(trainer)
    if args.steps > 0:
        overfit(trainer, args.steps, args.audio)
