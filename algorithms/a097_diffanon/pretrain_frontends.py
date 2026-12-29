"""Pretrain the codec, MPM, or speaker encoder from ordinary WAV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from diffanon.audio import crop_audio, load_wav, prosody_observations
from diffanon.codec import CodecConfig, SpeechCodec, multiscale_stft_loss
from diffanon.data import manifest_path
from diffanon.mpm import MPMConfig, MaskedProsodyModel, masked_prosody_loss
from diffanon.speaker import SpeakerEncoder, SpeakerEncoderConfig, SpeakerTrainingHead


class WaveDataset(Dataset):
    def __init__(self, manifest: Path, sample_rate: int, samples: int):
        self.sample_rate, self.samples = sample_rate, samples
        self.rows: list[tuple[Path, str]] = []
        for raw in manifest.read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            parts = raw.strip().split("\t")
            self.rows.append((manifest_path(manifest, parts[0]), parts[1] if len(parts) > 1 else "unknown"))
        if not self.rows:
            raise ValueError("empty manifest")
        ids = sorted({speaker for _, speaker in self.rows})
        self.speaker_to_id = {speaker: i for i, speaker in enumerate(ids)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, speaker = self.rows[index]
        wav = crop_audio(load_wav(path, self.sample_rate), self.samples, random=True)
        return wav, self.speaker_to_id[speaker]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("component", choices=("codec", "mpm", "speaker"))
    p.add_argument("--manifest", type=Path, required=True,
                   help="TSV rows: wav_path<TAB>speaker_id")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path,
                   help="continue from a component checkpoint with the same config")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--small", action="store_true",
                   help="use reduced dimensions but train for the requested --steps")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    sample_rate = 16_000
    ds = WaveDataset(args.manifest, sample_rate, round(args.seconds * sample_rate))
    loader = DataLoader(ds, args.batch_size, shuffle=True, drop_last=False)
    device = torch.device(args.device)

    if args.component == "codec":
        cfg = CodecConfig(hidden_dim=16, embedding_dim=64, num_codebooks=2,
                          codebook_size=32) if (args.smoke or args.small) else CodecConfig()
        model = SpeechCodec(cfg).to(device)
        head = None
    elif args.component == "mpm":
        cfg = MPMConfig(hidden_dim=32, layers=2, heads=4) if (args.smoke or args.small) else MPMConfig()
        model = MaskedProsodyModel(cfg).to(device)
        head = None
    else:
        cfg = (SpeakerEncoderConfig(hidden_dim=32, layers=1, embedding_dim=32)
               if (args.smoke or args.small) else SpeakerEncoderConfig())
        model = SpeakerEncoder(cfg).to(device)
        head = SpeakerTrainingHead(cfg.embedding_dim, len(ds.speaker_to_id)).to(device)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint.get("config") != vars(cfg):
            raise ValueError("resume checkpoint config does not match this run")
        model.load_state_dict(checkpoint["model"])
        if head is not None:
            if checkpoint.get("speaker_to_id") != ds.speaker_to_id:
                raise ValueError("resume checkpoint speaker map differs from this manifest")
            head.load_state_dict(checkpoint["head"])
    parameters = list(model.parameters()) + ([] if head is None else list(head.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    iterator = iter(loader)
    total = min(args.steps, 3) if args.smoke else args.steps
    model.train()
    for step in range(1, total + 1):
        try:
            waveform, speaker_id = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            waveform, speaker_id = next(iterator)
        waveform, speaker_id = waveform.to(device), speaker_id.to(device)
        if args.component == "codec":
            result = model(waveform)
            loss = multiscale_stft_loss(waveform, result["waveform"]) + result["vq_loss"]
        elif args.component == "mpm":
            observations = prosody_observations(waveform, sample_rate, cfg.hop_length, cfg.frame_length)
            loss = masked_prosody_loss(model(observations), observations)
        else:
            assert head is not None
            loss = torch.nn.functional.cross_entropy(head(model(waveform)), speaker_id)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == total:
            print(json.dumps({"component": args.component, "step": step,
                              "loss": float(loss.detach().cpu())}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"component": args.component, "config": vars(cfg), "model": model.state_dict()}
    if head is not None:
        checkpoint["head"] = head.state_dict()
        checkpoint["speaker_to_id"] = ds.speaker_to_id
    torch.save(checkpoint, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
