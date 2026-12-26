from dataclasses import asdict, dataclass, field, replace
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .data import TrainingData
from .model import Architecture, Easy, HOP


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Training:
    model: dict = field(default_factory=dict)
    batch_size: int = 64
    segment_samples: int = 10240
    steps: int = 50000
    seed: int = 2025
    lr: float = 0.0002
    lr_decay: float = 0.99
    weight_decay: float = 0.00001
    beta1: float = 0.8
    beta2: float = 0.99
    rec: float = 45.0
    adv: float = 1.0
    com: float = 1.0
    spk: float = 1.0
    lin: float = 1.0
    emo: float = 1.0
    grl: float = 1.0
    checkpoint_every: int = 1000
    log_every: int = 25


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        path = ROOT / "sources" / "HiFi-GAN"
        previous = sys.modules.get("utils")
        sys.modules["utils"] = import_file("easy_hifigan_utils", path / "utils.py")
        try:
            self.upstream = import_file("easy_hifigan_models", path / "models.py")
        finally:
            if previous is None:
                del sys.modules["utils"]
            else:
                sys.modules["utils"] = previous
        self.period = self.upstream.MultiPeriodDiscriminator()
        self.scale = self.upstream.MultiScaleDiscriminator()

    def forward(self, real, fake):
        mpd = self.period(real[:, None], fake[:, None])
        msd = self.scale(real[:, None], fake[:, None])
        return tuple(period + scale for period, scale in zip(mpd, msd))

    def discriminator_loss(self, real, fake):
        return sum((1 - r).square().mean() + f.square().mean() for r, f in zip(real, fake))

    def generator_loss(self, fake, real_features, fake_features):
        return self.upstream.generator_loss(fake)[0] + self.upstream.feature_loss(real_features, fake_features)


def save_torch(contents, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(contents, temporary)
    temporary.replace(path)


def load_generator(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Easy(Architecture(**state["architecture"]), len(state["speaker_ids"]),
                 state["tokens"], state["emotion_dim"])
    model.load_state_dict(state["model"])
    return model.eval().to(device)


def distributed_device(device):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world == 1:
        return torch.device(device), rank, world
    if torch.device(device).type != "cuda":
        raise ValueError("Distributed EASY training requires CUDA")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    return device, rank, world


def train(args):
    config = Training(**json.loads(args.config.read_text(encoding="utf-8")))
    steps = getattr(args, "steps", None)
    if steps is not None:
        config = replace(config, steps=steps)
    device, rank, world = distributed_device(args.device)
    try:
        run_training(args, config, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def adversarial_loss(discriminator, audio, fake):
    _, score, real_maps, fake_maps = discriminator(audio, fake)
    return discriminator.generator_loss(score, real_maps, fake_maps)


def objective(config, losses):
    return sum(getattr(config, key) * losses[key] for key in ("rec", "adv", "com", "spk", "lin", "emo"))


def mask_waveform(audio, lengths):
    return audio * (torch.arange(audio.shape[-1], device=audio.device) < lengths[:, None])


def accumulated_step(batch, partitions, model, discriminator, optimizers, config, step):
    microbatches = tuple(zip(*(tensor.chunk(partitions) for tensor in batch)))
    zero = batch[0].new_zeros(())
    disc_loss = zero
    if discriminator is not None:
        dopt = optimizers["discriminator"]
        dopt.zero_grad(set_to_none=True)
        # Each DDP rank starts from the same spectral-normalization state.
        spectral_buffers = [(value, value.clone()) for name, value in discriminator.named_buffers()
                            if name.endswith(("weight_u", "weight_v"))]
        for audio, lengths, *_ in microbatches:
            with torch.no_grad():
                for buffer, previous in spectral_buffers:
                    buffer.copy_(previous)
                speaker, _, _, codes, _, mask = model.encode(audio, lengths)
                fake = mask_waveform(model.decoder(codes * mask[..., None], speaker), lengths)
            real_score, fake_score, _, _ = discriminator(audio, fake)
            loss = discriminator.discriminator_loss(real_score, fake_score) / partitions
            loss.backward()
            disc_loss = disc_loss + loss.detach()
        dopt.step()
        discriminator.eval().requires_grad_(False)

    opt = optimizers["model"]
    opt.zero_grad(set_to_none=True)
    averages = {}
    for microbatch in microbatches:
        fake, losses = model(*microbatch, config.grl)
        losses["adv"], losses["disc"] = zero, disc_loss
        if discriminator is not None:
            audio, lengths, *_ = microbatch
            losses["adv"] = adversarial_loss(discriminator, audio, mask_waveform(fake, lengths))
        losses["total"] = objective(config, losses)
        if not torch.isfinite(losses["total"]).item():
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        (losses["total"] / partitions).backward()
        for key, value in losses.items():
            averages[key] = averages.get(key, zero) + value.detach() / partitions
    opt.step()
    if discriminator is not None:
        discriminator.train().requires_grad_(True)
    return averages


def run_training(args, config, device, rank, world):
    torch.manual_seed(config.seed)
    architecture = Architecture(**config.model)
    if config.segment_samples < HOP or config.segment_samples % HOP:
        raise ValueError("segment_samples must be a positive multiple of 320")
    if min(config.batch_size, config.steps, config.checkpoint_every, config.log_every) <= 0:
        raise ValueError("Batch, step and logging values must be positive")
    accumulation = getattr(args, "accumulation_steps", 1)
    if accumulation < 1 or (world > 1 and accumulation != 1):
        raise ValueError("Gradient accumulation requires a positive partition count on one device")
    partitions = world * accumulation
    if config.batch_size % partitions:
        raise ValueError("Global batch_size must be divisible by the number of batch partitions")
    data = TrainingData(args.manifest, args.features, config.segment_samples, config.seed)
    if len(data.speakers) < 2 or len(data) < config.batch_size:
        raise ValueError("Training needs at least two speakers and enough utterances to form a global batch")
    local_batch = config.batch_size // world
    batches = len(data) // config.batch_size
    model = Easy(architecture, len(data.speakers), data.metadata["tokens"], data.metadata["emotion_dim"]).to(device)
    discriminator = Discriminator().to(device) if config.adv else None
    models = {"model": model}
    if discriminator is not None:
        models["discriminator"] = discriminator
    optimizers = {key: torch.optim.AdamW(value.parameters(), lr=config.lr,
                                        betas=(config.beta1, config.beta2), weight_decay=config.weight_decay)
                  for key, value in models.items()}
    schedulers = {key: torch.optim.lr_scheduler.ExponentialLR(opt, config.lr_decay)
                  for key, opt in optimizers.items()}
    signature = {"architecture": asdict(architecture), "speaker_ids": data.speakers,
                 "tokens": data.metadata["tokens"], "emotion_dim": data.metadata["emotion_dim"],
                 "training": asdict(config), "features": data.metadata, "world": partitions}
    step = 0
    log_path = args.output / "losses.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key, value in signature.items():
            if key == "training":
                old = dict(state[key], steps=config.steps, checkpoint_every=config.checkpoint_every, log_every=config.log_every)
                matches = old == value
            else:
                matches = state[key] == value
            if not matches:
                raise ValueError(f"Cannot resume with different {key}")
        step = state["step"]
        for key, value in models.items():
            value.load_state_dict(state[key])
            optimizers[key].load_state_dict(state["optimizers"][key])
            schedulers[key].load_state_dict(state["schedulers"][key])
        if rank == 0 and log_path.is_file():
            kept = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                    if json.loads(line)["step"] <= step]
            log_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    elif (args.output / "latest.pt").exists() or log_path.exists():
        raise FileExistsError("Use --resume or a fresh output directory")

    wrapped = {key: DistributedDataParallel(value, device_ids=[device.index]) if world > 1 else value
               for key, value in models.items()}
    while step < config.steps:
        data.epoch, cursor = divmod(step, batches)
        random = torch.Generator().manual_seed(config.seed + data.epoch)
        order = torch.randperm(len(data), generator=random)[:batches * config.batch_size]
        order = order.reshape(batches, world, local_batch)[cursor:, rank].flatten().tolist()
        loader = DataLoader(data, batch_size=local_batch, sampler=order, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
        for batch in loader:
            batch = tuple(tensor.to(device, non_blocking=True) for tensor in batch)
            if accumulation > 1:
                items = accumulated_step(batch, accumulation, model, discriminator, optimizers, config, step + 1)
            else:
                audio, lengths, speakers, tokens, emotion = batch
                opt = optimizers["model"]
                opt.zero_grad(set_to_none=True)
                fake, losses = wrapped["model"](audio, lengths, speakers, tokens, emotion, config.grl)
                zero = audio.new_zeros(())
                losses["adv"], losses["disc"] = zero, zero
                if discriminator is not None:
                    fake = mask_waveform(fake, lengths)
                    dopt = optimizers["discriminator"]
                    dopt.zero_grad(set_to_none=True)
                    real_score, fake_score, _, _ = wrapped["discriminator"](audio, fake.detach())
                    loss_d = discriminator.discriminator_loss(real_score, fake_score)
                    losses["disc"] = loss_d.detach()
                    loss_d.backward()
                    dopt.step()
                    discriminator.eval().requires_grad_(False)
                    losses["adv"] = adversarial_loss(discriminator, audio, fake)
                total = objective(config, losses)
                if not torch.isfinite(total).item():
                    raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
                total.backward()
                opt.step()
                if discriminator is not None:
                    discriminator.train().requires_grad_(True)
                items = dict(losses, total=total)
            step += 1
            if step % batches == 0:
                for scheduler in schedulers.values():
                    scheduler.step()
            if step == 1 or step % config.log_every == 0 or step == config.steps:
                values = torch.stack([value.detach() for value in items.values()])
                if world > 1:
                    dist.all_reduce(values, op=dist.ReduceOp.SUM)
                    values /= world
                if rank == 0:
                    line = json.dumps(dict(step=step, **dict(zip(items, values.cpu().tolist()))))
                    print(line, flush=True)
                    with log_path.open("a", encoding="utf-8") as stream:
                        stream.write(line + "\n")
            if rank == 0 and (step % config.checkpoint_every == 0 or step == config.steps):
                state = dict(signature, step=step, **{key: value.state_dict() for key, value in models.items()},
                             optimizers={key: value.state_dict() for key, value in optimizers.items()},
                             schedulers={key: value.state_dict() for key, value in schedulers.items()})
                save_torch(state, args.output / "latest.pt")
            if step == config.steps:
                break
    if rank == 0:
        generator = {key: signature[key] for key in ("architecture", "speaker_ids", "tokens", "emotion_dim")}
        save_torch(dict(generator, model=model.state_dict(), step=step), args.output / "generator.pt")
