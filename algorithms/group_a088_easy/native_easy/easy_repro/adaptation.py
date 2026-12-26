import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import read_audio, read_manifest, sha256_file
from .model import HOP
from .training import load_generator, save_torch


@torch.no_grad()
def prepare_segments(model, manifest, size, random, utterance_context, reference_mix):
    rows = read_manifest(manifest)
    segments, codes, speakers = [], [], []
    speaker_groups = defaultdict(list)
    for row in rows:
        waveform = torch.from_numpy(read_audio(row["audio"]))
        if len(waveform) < size:
            continue
        choices = (len(waveform) - size) // HOP + 1
        starts = []
        for i in torch.randperm(choices, generator=random)[:3]:
            start = int(i) * HOP
            segment = waveform[start:start + size]
            if segment.square().mean() >= 1e-4:
                segments.append(segment)
                starts.append(start // HOP)
        if utterance_context and starts:
            padded = F.pad(waveform[None], (0, (-len(waveform)) % HOP))
            speaker, layers, _, _, _, _ = model.encode(padded, torch.tensor([len(waveform)]))
            latents = torch.stack(layers).sum(0)[0]
            codes.append(torch.stack([latents[start:start + size // HOP] for start in starts]))
            speakers.append(speaker.expand(len(starts), -1))
            if reference_mix:
                speaker_groups[row["speaker"]].append((len(segments) - len(starts), len(segments), speaker[0]))
    if not segments:
        raise ValueError("No training segments with speech at the requested length")

    waveforms = torch.stack(segments)
    mels = []
    for batch in waveforms.split(8):
        if not utterance_context:
            lengths = torch.full((len(batch),), size)
            speaker, layers, _, _, _, _ = model.encode(batch, lengths)
            codes.append(torch.stack(layers).sum(0))
            speakers.append(speaker)
        mels.append(model.mel(batch))
    sources = torch.cat(speakers)
    references = None
    if reference_mix:
        references = sources.clone()
        for group in speaker_groups.values():
            if len(group) > 1:
                total = torch.stack([vector for _, _, vector in group]).sum(0)
                for begin, end, vector in group:
                    references[begin:end] = (total - vector) / (len(group) - 1)
    return waveforms, torch.cat(codes), sources, torch.cat(mels), references


def log_magnitude(waveform, window):
    return torch.stft(waveform, len(window), len(window) // 4, window=window,
                      pad_mode="constant", return_complex=True).abs().clamp_min(1e-4).log()


def main():
    parser = argparse.ArgumentParser(description="Adapt an EASY checkpoint's waveform decoder on CPU")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--save-every", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--segment-samples", type=int, default=20480)
    parser.add_argument("--utterance-context", action="store_true",
                        help="Encode the whole utterance before selecting decoder training segments")
    parser.add_argument("--speaker-reference-mix", type=float, default=0.0,
                        help="Maximum interpolation weight for vectors from other utterances by the same speaker")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if (min(args.steps, args.save_every, args.batch_size, args.threads) <= 0
            or args.segment_samples < HOP or args.segment_samples % HOP):
        parser.error("Use positive counts and a segment size divisible by 320")
    if not 0 <= args.speaker_reference_mix <= 1 or (args.speaker_reference_mix and not args.utterance_context):
        parser.error("A nonzero speaker-reference-mix must be in [0, 1] and requires --utterance-context")

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random = torch.Generator().manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_generator(args.checkpoint, torch.device("cpu")).requires_grad_(False)
    wave, codes, speakers, targets, speaker_references = prepare_segments(
        model, args.manifest, args.segment_samples, random, args.utterance_context, args.speaker_reference_mix
    )
    print(f"Cached {len(wave)} training segments", flush=True)

    decoder = model.decoder.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, betas=(0.8, 0.99))
    windows = tuple(torch.hann_window(size) for size in (256, 512, 1024))
    config = dict(source_sha256=sha256_file(args.checkpoint), manifest_sha256=sha256_file(args.manifest),
                  segments=len(wave), segment_samples=args.segment_samples, batch_size=args.batch_size,
                  lr=args.lr, seed=args.seed, utterance_context=args.utterance_context,
                  speaker_reference_mix=args.speaker_reference_mix)
    (args.output / "adaptation.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with (args.output / "losses.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            index = torch.randint(len(wave), (args.batch_size,), generator=random)
            reference = wave[index]
            conditioned = speakers[index]
            if speaker_references is not None:
                weights = args.speaker_reference_mix * torch.rand((len(index), 1), generator=random)
                conditioned = torch.lerp(conditioned, speaker_references[index], weights)
            generated = decoder(codes[index], conditioned)
            delta = model.mel(generated) - targets[index]
            mel = delta.abs().mean() + delta.square().mean().clamp_min(1e-12).sqrt()
            spectral = sum(F.l1_loss(log_magnitude(generated, window), log_magnitude(reference, window))
                           for window in windows) / len(windows)
            loss = mel + 0.35 * spectral
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at decoder update {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 10.0)
            optimizer.step()
            if step == 1 or step % 20 == 0 or step == args.steps:
                line = json.dumps(dict(step=step, loss=float(loss.detach()), mel=float(mel.detach()),
                                       spectral=float(spectral.detach())))
                print(line, flush=True)
                log.write(line + "\n")
            if step % args.save_every == 0 or step == args.steps:
                save_torch(dict(checkpoint, model=model.state_dict(),
                                decoder_adaptation=dict(config, steps=step)),
                           args.output / f"decoder-{step:04d}.pt")


if __name__ == "__main__":
    main()
