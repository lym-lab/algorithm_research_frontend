'''Run from the package root: python scripts/train.py --config configs/huawei_t4.yaml.'''
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maskmark import KeyPool, MaskMarkConfig, MaskMarkSystem, load_config, matching_score
from maskmark.dataset import SpeechWatermarkDataset, SyntheticSpeechDataset, load_bank
from maskmark.losses import AutoClip, GradScaler, MultiResolutionSTFTLoss
from maskmark.stft import normalize_energy, phase_shift
from maskmark.transforms import DifferentiableChannelSimulation


def bit_loss(logits: Tensor, keys: Tensor) -> Tensor:
    return F.binary_cross_entropy_with_logits(logits.float(), keys.unsqueeze(-1).expand_as(logits))


class Trainer:
    def __init__(self, config: MaskMarkConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        train = config.training
        self.model = MaskMarkSystem(config).to(device)
        self.keys = KeyPool(train.seed).keys.to(device)
        self.channel = DifferentiableChannelSimulation(
            config.transforms, config.stft,
            load_bank(train.noise_root, config.stft.sample_rate, seed=train.seed),
            load_bank(train.rir_root, config.stft.sample_rate, rir=True, seed=train.seed),
        ).to(device)
        self.spectral = MultiResolutionSTFTLoss().to(device)
        self.clippers = [AutoClip(train.clip_percentile) for _ in range(2)]
        self.optimizer = torch.optim.NAdam(self.model.parameters(), lr=train.lr, betas=train.betas,
                                           weight_decay=train.weight_decay)
        self.scaler = GradScaler(enabled=train.amp and device.type == 'cuda', init_scale=1024)
        self.history: list[dict] = []
        self.step = 0

    def spec_weight(self, step: int) -> float:
        train = self.config.training
        elapsed = step - train.spec_warmup_steps
        if elapsed <= 0:
            return train.spec_weight_start
        if elapsed >= train.spec_ramp_steps:
            return train.spec_weight_end
        fraction = elapsed / train.spec_ramp_steps
        return train.spec_weight_start + fraction * (train.spec_weight_end - train.spec_weight_start)

    def micro_step(self, audio: Tensor, keys: Tensor, plan: list[str]) -> Tensor:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
            marked = self.model.embedder(audio, keys)
            logits = self.model.detector(self.channel(marked, plan))
            bce = bit_loss(logits, keys)
            spec = self.spectral(marked, audio)
            w_spec = self.spec_weight(self.step + 1)
            loss = (bce + w_spec * spec) / self.config.training.grad_accum_steps
        self.scaler.scale(loss).backward()
        ber = 1 - matching_score(logits.detach(), keys, False).mean()
        return torch.stack((bce.detach(), spec.detach(), ber))

    def update(self) -> bool:
        self.scaler.unscale_(self.optimizer)
        for module, clipper in zip((self.model.embedder, self.model.detector), self.clippers):
            threshold = clipper(module.parameters())
            if not math.isfinite(threshold) and not self.scaler.is_enabled():
                raise FloatingPointError('Nonfinite gradient')
        previous = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return self.scaler.get_scale() >= previous

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        positives, negatives, errors, snrs = [], [], [], []
        total, count = 0.0, 0
        w_spec = self.spec_weight(self.step)
        for batch in loader:
            clean = normalize_energy(batch.to(self.device), self.config.stft.target_dbfs)
            keys = self.keys[torch.arange(count, count + len(clean), device=self.device) % len(self.keys)]
            marked, logits = self.model(clean, keys)
            positives.append(matching_score(logits, keys))
            negatives.append(self.model.score(clean, keys))
            errors.append(1 - matching_score(logits, keys, False).mean(-1))
            snrs.append(20 * torch.log10(clean.norm(dim=1).clamp_min(1e-8) /
                                         (clean - marked).norm(dim=1).clamp_min(1e-8)))
            total += (bit_loss(logits, keys) + w_spec * self.spectral(marked, clean)).item() * len(clean)
            count += len(clean)
        self.model.train()
        negative = torch.cat(negatives)
        target = self.config.inference.target_fpr
        threshold = calibrate(negative, target)
        return {'spec_weight': w_spec, 'val_loss': total / count, 'ber': torch.cat(errors).mean().item(),
                'snr_db': torch.cat(snrs).mean().item(), 'threshold': threshold,
                'fpr': (negative >= threshold).float().mean().item(),
                f'tpr@{target:.2%}fpr': (torch.cat(positives) >= threshold).float().mean().item()}

    def save(self, path: Path) -> None:
        threshold = self.history[-1]['threshold'] if self.history else self.config.inference.threshold
        state = dict(calibrated_threshold=threshold, step=self.step, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                     scaler=self.scaler.state_dict(), clips=[clip.history for clip in self.clippers],
                     keys=self.keys, history=self.history, config=asdict(self.config), rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None)
        temp = path.with_suffix('.tmp')
        # PyTorch 2.1's weights-only reader supports protocol 2 and nested primitives.
        torch.save(state, temp, pickle_protocol=2)
        temp.replace(path)

    def resume(self, path: Path) -> None:
        state = torch.load(path, weights_only=True, map_location='cpu')
        current = asdict(self.config)
        for field in ('steps', 'workers', 'output', 'save_every', 'validate_every', 'amp'):
            state['config']['training'].pop(field)
            current['training'].pop(field)
        if current != state['config']:
            raise ValueError('Checkpoint configuration mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if state['scaler'] and self.scaler.is_enabled():
            self.scaler.load_state_dict(state['scaler'])
        for clipper, history in zip(self.clippers, state['clips']):
            clipper.history = history
        self.keys = KeyPool(keys=state['keys']).keys.to(self.device)
        self.step, self.history = state['step'], state['history']
        torch.set_rng_state(state['rng'])
        if self.device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'], self.device)


def calibrate(negative: Tensor, target: float = 0.01) -> float:
    '''Smallest 512-bit score above the first excluded negative, including ties.'''
    allowed = math.floor(len(negative) * target)
    return negative.sort(descending=True).values[allowed].item() + 1 / 512


def batches(size: int, start: int, config: MaskMarkConfig) -> Iterator[list[tuple[int, int]]]:
    train = config.training
    for step in range(start, train.steps):
        rng = random.Random(train.seed + step)
        for _ in range(train.grad_accum_steps):
            yield [(rng.randrange(size), rng.getrandbits(63)) for _ in range(train.micro_batch_size)]


def dataset(config: MaskMarkConfig, split: str) -> Dataset:
    train = config.training
    if train.synthetic:
        return SyntheticSpeechDataset(seed=train.seed + (100000 if split == 'val' else 0),
                                      sample_rate=config.stft.sample_rate)
    if not train.data_root:
        raise ValueError('Specify --data-root or explicitly select synthetic data')
    return SpeechWatermarkDataset(train.data_root, split, train.seed, config.stft.sample_rate)


def write_history(path: Path, history: list[dict]) -> None:
    for suffix in ('json', 'csv'):
        temp = path / f'metrics.{suffix}.tmp'
        with temp.open('w', encoding='utf-8', newline='') as stream:
            if suffix == 'json':
                json.dump(history, stream, indent=2, allow_nan=False)
            else:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
        temp.replace(path / f'metrics.{suffix}')


def run(config: MaskMarkConfig, device: torch.device, resume: Path | None = None,
        milestone_every: int = 10000) -> None:
    train = config.training
    torch.manual_seed(train.seed)
    output = Path(train.output)
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / 'last.pt').exists():
        raise FileExistsError('Use --resume or a new output directory')
    training, validation = dataset(config, 'train'), dataset(config, 'val')
    trainer = Trainer(config, device)
    if resume:
        trainer.resume(resume)
    generator = torch.Generator().manual_seed(train.seed)
    loader = iter(DataLoader(training, batch_sampler=batches(len(training), trainer.step, config),
                             num_workers=train.workers, pin_memory=device.type == 'cuda', generator=generator))
    indices = random.Random(train.seed).sample(range(len(validation)), min(train.val_samples, len(validation)))
    val_loader = DataLoader(validation, batch_size=train.micro_batch_size, sampler=indices, generator=generator)
    for step in range(trainer.step + 1, train.steps + 1):
        plan = trainer.channel.sample()
        stats = []
        for _ in range(train.grad_accum_steps):
            audio = next(loader).to(device, non_blocking=True)
            clean = phase_shift(normalize_energy(audio, config.stft.target_dbfs))
            keys = trainer.keys[torch.randint(64, (len(audio),), device=device)]
            stats.append(trainer.micro_step(clean, keys, plan))
        updated = trainer.update()
        trainer.step = step
        means = torch.stack(stats).mean(0)
        if not torch.isfinite(means).all() or trainer.scaler.get_scale() < 1e-6:
            raise FloatingPointError(f'Unstable training at step {step}')
        if not updated:
            print(f'AMP overflow at {step}; skipped optimizer update', flush=True)
        if step % train.validate_every == 0 or step == train.steps:
            row = dict(step=step, train_bce=means[0].item(), train_spec=means[1].item(),
                       train_ber=means[2].item(), **trainer.validate(val_loader))
            metric = f'tpr@{config.inference.target_fpr:.2%}fpr'
            best = max(((r[metric], -r['val_loss']) for r in trainer.history), default=(-1, 0))
            trainer.history.append(row)
            if (row[metric], -row['val_loss']) > best:
                trainer.save(output / 'best.pt')
            print(json.dumps(row), flush=True)
            write_history(output, trainer.history)
        if milestone_every > 0 and step % milestone_every == 0:
            trainer.save(output / f'step_{step:06d}.pt')
        if step % train.save_every == 0 or step == train.steps:
            trainer.save(output / 'last.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/huawei_t4.yaml')
    parser.add_argument('--milestone-every', type=int, default=10000, help='0 disables snapshots')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--data-root')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    config = load_config(args.config)
    overrides = {name: getattr(args, name) for name in ('steps', 'output', 'data_root') if getattr(args, name) is not None}
    if args.data_root:
        overrides['synthetic'] = False
    run(replace(config, training=replace(config.training, **overrides)), torch.device(args.device), args.resume, args.milestone_every)
