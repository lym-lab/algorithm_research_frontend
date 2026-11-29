"""Train from the published AlignMark architecture for Table IV."""

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from distortions import compress, resample
from methods import working_directory
from reconstruction import Reconstructions
from variants import without_pyramid


LOSS_WEIGHTS = {
    "vad": 1.0, "auditory": 0.1, "speaker": 0.1, "latent": 0.1, "wave": 0.01,
    "mel": 0.1, "adversarial": 0.5, "sisnr": 0.01, "decode": 4.0,
}


class SpeechClips(torch.utils.data.Dataset):
    def __init__(self, files, length, stochastic):
        self.files = files
        self.length = length
        self.stochastic = stochastic

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        audio, rate = sf.read(self.files[index], dtype="float32", always_2d=True)
        audio = resample(audio.mean(axis=1), rate, 16000)
        available = max(0, len(audio) - self.length)
        first = random.randrange(available + 1) if self.stochastic else available // 2
        pcm = audio[first:first + self.length]
        return torch.from_numpy(np.pad(pcm, (0, self.length - len(pcm))))[None]


def module_state(wrapper):
    return wrapper.model.state_dict()


def si_snr_loss(source, audio):
    source = source - source.mean(-1, keepdim=True)
    audio = audio - audio.mean(-1, keepdim=True)
    projection = source * (audio * source).sum(-1, keepdim=True) / source.square().sum(-1, keepdim=True).clamp_min(1e-8)
    ratio = (projection.square().sum(-1) + 1e-8) / ((audio - projection).square().sum(-1) + 1e-8)
    return -10 * ratio.log10().mean()


class Trainer:
    def __init__(self, upstream, protocol, variant, device, learning_rate):
        self.device = device
        self.variant = variant
        self.upstream = upstream
        self.protocol = protocol
        released = upstream / "AlignMark"
        sys.path[:0] = [str(released), str(upstream / "AudioCraft")]
        from base import WatermarkBase
        from main import build_cfg
        from loudnessloss import TFLoudnessRatio
        from resemblyzer import VoiceEncoder
        from speechtokenizer.discriminators import MultiScaleSTFTDiscriminator
        from speechtokenizer.trainer.loss import adversarial_loss, discriminator_loss

        with working_directory(released):
            self.system = WatermarkBase(build_cfg(device))
        self.system.vae.eval()
        self.system.model.encoder.load_state_dict(self.system.vae.encoder.state_dict(), strict=True)
        if variant == "no_pyramid":
            without_pyramid(self.system.model.detector)
            self.system.model.to(device)
        if variant == "no_fusion":
            self.system.fusion_model.requires_grad_(False)
        self.discriminator = MultiScaleSTFTDiscriminator(32).to(device)
        self.masking = TFLoudnessRatio(sample_rate=16000, n_bands=16).to(device)
        self.speaker = VoiceEncoder(device=device, verbose=False).eval().requires_grad_(False)
        # cuDNN needs training-mode reserve space to propagate gradients through frozen recurrent layers.
        for frozen in (self.system.vae.decoder, self.speaker):
            for layer in frozen.modules():
                if isinstance(layer, nn.RNNBase):
                    if layer.dropout:
                        raise ValueError("A frozen recurrent layer unexpectedly uses dropout")
                    layer.train()
        self.speaker_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, hop_length=160, n_mels=40, norm="slaney", mel_scale="slaney",
        ).to(device)
        self.mel = nn.ModuleList([
            torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=n, hop_length=n // 4, n_mels=64, power=1,
            )
            for n in (256, 512, 1024)
        ]).to(device)
        self.generator_optim = torch.optim.Adam(
            [parameter for model in (self.system.model, self.system.fusion_model)
             for parameter in model.parameters() if parameter.requires_grad],
            lr=learning_rate,
        )
        self.discriminator_optim = torch.optim.Adam(self.discriminator.parameters(), lr=learning_rate)
        self.reconstruction = Reconstructions(upstream, device, protocol["reconstruction"])
        self.adversarial_loss = adversarial_loss
        self.discriminator_loss = discriminator_loss

    def embedding(self, source):
        features = self.speaker_mel(source.squeeze(1)).transpose(1, 2)
        return self.speaker(features)

    def distort(self, marked, voiced, rng, light=False):
        count, _, length = marked.shape
        if light:
            name = rng.choice(["identity", "mask", "replace", "shuffle", "filter"])
        else:
            name = rng.choice(["identity", "mask", "replace", "shuffle", "filter", "MP3", "EnCodec", "Vocos"])
        if name == "identity":
            return marked, voiced
        if name in {"mask", "replace"}:
            span = length // 5
            offset = rng.randrange(length - span + 1)
            edited, labels = marked.clone(), voiced.clone()
            replacement = marked.roll(1, dims=0) if name == "replace" and count > 1 else torch.zeros_like(marked)
            edited[..., offset:offset + span] = replacement[..., offset:offset + span]
            labels[..., offset:offset + span] = False
            return edited, labels
        if name == "shuffle":
            block = 3200
            blocks = length // block
            indexes = list(range(blocks))
            rng.shuffle(indexes)
            index = torch.tensor(indexes, device=marked.device)
            def reorder(tensor):
                prefix = tensor[..., :blocks * block].unflatten(-1, (blocks, block)).index_select(-2, index)
                return torch.cat((prefix.flatten(-2), tensor[..., blocks * block:]), -1)
            return reorder(marked), reorder(voiced)
        if name == "filter":
            return torchaudio.functional.lowpass_biquad(marked, 16000, 4000), voiced

        with torch.no_grad():
            altered = []
            for pcm in marked.squeeze(1).float().cpu().numpy():
                if not np.isfinite(pcm).all():
                    raise FloatingPointError(f"Non-finite waveform before {name} encoding")
                # Audio codecs expect normalized floating-point PCM.
                pcm = np.clip(pcm, -1.0, 1.0)
                if name == "MP3":
                    result = compress(pcm, 16000, "MP3", self.protocol["traditional"]["MP3"]["bitrate_kbps"])
                else:
                    result = self.reconstruction.apply(name, pcm, 16000, np.random.default_rng(0))
                length_difference = length - len(result)
                altered.append(np.pad(result, (0, max(0, length_difference)))[:length])
            reconstructed = torch.from_numpy(np.stack(altered)).to(marked)[:, None]
        return marked + (reconstructed - marked).detach(), voiced

    def step(self, audio, rng, generator, train, light):
        source = audio.to(self.device, non_blocking=True)
        bits = torch.randint(0, 2, (len(audio), 16), device=self.device, generator=generator)
        goals = (bits.reshape(len(audio), 4, 4) * bits.new_tensor([8, 4, 2, 1])).sum(-1)
        base = self.system
        with torch.no_grad():
            latent = base.vae.encode(source)
            speaker_features = self.embedding(source)
        encoded = base.model(latent, bits)
        pseudo = base.vae.decode(encoded)[..., :source.size(-1)]
        source = source[..., :pseudo.size(-1)]
        watermarked = pseudo if self.variant == "no_fusion" else base.fusion_model(source, pseudo)

        if train:
            self.discriminator.requires_grad_(True)
            self.discriminator_optim.zero_grad(set_to_none=True)
            real, fake, _, _ = self.discriminator(source, watermarked.detach())
            self.discriminator_loss(real, fake).backward()
            self.discriminator_optim.step()
        self.discriminator.requires_grad_(False)
        smooth_power = F.avg_pool1d(source.square(), kernel_size=320, stride=320, ceil_mode=True)
        threshold = smooth_power.amax(dim=-1, keepdim=True).mul(1e-3).clamp_min(1e-7)
        voiced = F.interpolate((smooth_power > threshold).float(), size=source.size(-1), mode="nearest") > 0
        distorted, voiced = self.distort(watermarked, voiced, rng, light)
        frame_logits, logits = base.model.detector(base.model.encoder(distorted))
        frame_labels = F.interpolate(voiced.float(), size=frame_logits.size(-1), mode="nearest").squeeze(1)
        _, fake, _, _ = self.discriminator(source, watermarked)
        losses = {
            "decode": F.cross_entropy(logits.flatten(0, 1), goals.flatten()),
            "vad": F.binary_cross_entropy_with_logits(frame_logits / 2.0, frame_labels),
            "auditory": self.masking(watermarked, source),
            "speaker": (1 - F.cosine_similarity(self.embedding(watermarked), speaker_features, dim=1)).mean(),
            "latent": (1 - F.cosine_similarity(latent, encoded, dim=1)).mean(),
            "wave": F.l1_loss(watermarked, source),
            "mel": torch.stack([
                F.l1_loss(mel(watermarked).clamp_min(1e-5).log(), mel(source).clamp_min(1e-5).log())
                for mel in self.mel
            ]).mean(),
            "adversarial": self.adversarial_loss(fake),
            "sisnr": si_snr_loss(source, watermarked),
        }
        weights = dict(LOSS_WEIGHTS)
        if self.variant == "no_vad":
            weights["vad"] = 0.0
        total = sum(losses[key] * weight for key, weight in weights.items())
        if not torch.isfinite(total).item():
            raise FloatingPointError(f"Non-finite loss: { {key: val.item() for key, val in losses.items()} }")
        if train:
            self.generator_optim.zero_grad(set_to_none=True)
            total.backward()
            self.generator_optim.step()
        return total.detach().item()

    def read_checkpoint(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.system.model.load_state_dict(data["model_state_dict"])
        self.system.fusion_model.load_state_dict(data["fusion_state_dict"])
        self.discriminator.load_state_dict(data["discriminator"])
        self.generator_optim.load_state_dict(data["generator_optim"])
        self.discriminator_optim.load_state_dict(data["discriminator_optim"])
        return data["epoch"], data["best"]

    def save(self, directory, epoch, value, best, variant):
        directory.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(directory).free < 3 * 1024 ** 3:
            raise OSError("Less than 3 GiB available on data disk before saving a training checkpoint")
        model = {
            "model_state_dict": module_state(self.system.model),
            "fusion_state_dict": module_state(self.system.fusion_model),
        }
        if value < best:
            best = value
            temporary = directory / "best.tmp"
            torch.save({**model, "epoch": epoch, "loss": value, "variant": variant}, temporary)
            temporary.replace(directory / "best.pth")
        temporary = directory / "latest.tmp"
        torch.save({
            **model, "epoch": epoch, "best": best, "variant": variant,
            "discriminator": self.discriminator.state_dict(),
            "generator_optim": self.generator_optim.state_dict(),
            "discriminator_optim": self.discriminator_optim.state_dict(),
        }, temporary)
        temporary.replace(directory / "latest.pth")
        return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=["full", "no_fusion", "no_vad", "no_pyramid"], required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--sample-length", type=int, default=32000)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads(args.protocol.read_text())
    seed = protocol["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    load = lambda path, stochastic: SpeechClips(path.read_text().splitlines(), args.sample_length, stochastic)
    train = load(args.train, True)
    validation = load(args.validation, False)
    if not len(train) or not len(validation):
        raise ValueError("Missing training or validation utterances")
    if not args.smoke and set(train.files) & set(validation.files):
        raise ValueError("Train and validation utterances must be disjoint")
    loader_seed = torch.Generator()
    train_loader = torch.utils.data.DataLoader(
        train, args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, generator=loader_seed,
    )
    val_loader = torch.utils.data.DataLoader(validation, args.batch, num_workers=args.workers, pin_memory=True)
    trainer = Trainer(args.upstream.resolve(), protocol, args.variant, args.device, args.learning_rate)
    latest = args.out / "latest.pth"
    previous, best = trainer.read_checkpoint(latest) if latest.exists() else (0, float("inf"))
    for epoch in range(previous + 1, args.epochs + 1):
        epoch_started = time.monotonic()
        loader_seed.manual_seed(seed + epoch)
        train_rng = random.Random(seed + epoch)
        train_generator = torch.Generator(device=args.device).manual_seed(seed + epoch)
        if args.smoke:
            loss = trainer.step(next(iter(train_loader)), train_rng, train_generator, train=True, light=True)
            print(f"Verified one optimizer step for {args.variant}, loss={loss:.6f}", flush=True)
            return
        total = 0.0
        for index, batch in enumerate(train_loader, 1):
            total += trainer.step(batch, train_rng, train_generator, train=True, light=False)
            if index == args.benchmark_steps:
                seconds = time.monotonic() - epoch_started
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if args.device.startswith("cuda") else 0
                print(f"{index} training batches, {seconds / index:.2f} s/batch, peak {peak:.2f} GiB", flush=True)
                return
            if index == 1 or index % 100 == 0:
                print(f"{args.variant}, epoch {epoch}, step {index}/{len(train_loader)}, loss {total / index:.6f}", flush=True)
        with torch.no_grad():
            valid_rng = random.Random(seed)
            valid_generator = torch.Generator(device=args.device).manual_seed(seed)
            val = np.mean([trainer.step(batch, valid_rng, valid_generator, train=False, light=False) for batch in val_loader])
        best = trainer.save(args.out, epoch, float(val), best, args.variant)
        print(f"{args.variant}: epoch {epoch}/{args.epochs}, validation loss {val:.6f}, elapsed {time.monotonic() - epoch_started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
