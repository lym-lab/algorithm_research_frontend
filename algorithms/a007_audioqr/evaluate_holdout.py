"""Measure clean AudioQR WAV round-trip recovery on a fixed holdout set."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.io import wavfile

from check_wav_roundtrip import MESSAGE_SIZE, SAMPLE_RATE, SEGMENT_SIZE
from models import NFTAudio


def signal_to_noise(reference, difference):
    signal = reference.square().sum().item()
    noise = difference.square().sum().item()
    return float(10 * np.log10(signal / noise)) if signal and noise else float("nan")


def evaluate(model, path, messages, device, temporary_wav, noise_levels, noise_generator):
    rate, pcm = wavfile.read(path)
    if rate != SAMPLE_RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError(f"Expected mono 16-bit PCM at {SAMPLE_RATE} Hz: {path}")
    blocks = min(3, pcm.size // SEGMENT_SIZE)
    if not blocks:
        raise ValueError(f"Audio is shorter than one model block: {path}")
    for block in range(blocks):
        start = block * SEGMENT_SIZE
        clean = torch.from_numpy(pcm[start:start + SEGMENT_SIZE].copy()).to(device).float() / 32768
        for index, message in enumerate(messages):
            marked = model.embed(clean[None], message[None].float())[0, 0]
            quantized = (marked * 32768).round().clamp(-32768, 32767).short()
            wavfile.write(temporary_wav, rate, quantized.cpu().numpy())
            _, saved_pcm = wavfile.read(temporary_wav)
            saved = torch.from_numpy(saved_pcm).to(device).float() / 32768
            row = {
                "audio": path.name,
                "block": block,
                "payload": index,
                "expected_bits": "".join(map(str, message.tolist())),
                "bits": MESSAGE_SIZE,
            }
            if not noise_levels:
                yield decode(model.decoder, saved, message, row)
                continue

            embedding_snr = signal_to_noise(clean, saved - clean)
            yield decode(model.decoder, saved, message, {
                **row, "condition": "clean", "noise_snr_db": "",
                "embedding_snr_db": embedding_snr, "decoder": "clean",
            })
            yield decode(model.robust_decoder, saved, message, {
                **row, "condition": "clean", "noise_snr_db": "",
                "embedding_snr_db": embedding_snr, "decoder": "robust",
            })
            noise = torch.randn(saved.shape, generator=noise_generator).to(device)
            noise = noise * (saved.square().mean() / noise.square().mean()).sqrt()
            for db in noise_levels:
                noisy = (saved + noise * 10 ** (-db / 20)).clamp(-1, 1)
                yield decode(model.robust_decoder, noisy, message, {
                    **row, "condition": f"gaussian_{db:g}dB",
                    "noise_snr_db": signal_to_noise(saved, noisy - saved),
                    "embedding_snr_db": embedding_snr, "decoder": "robust",
                })


def decode(decoder, audio, message, row):
    scores, _ = decoder(audio[None, None])
    recovered = (scores.reshape(MESSAGE_SIZE) >= 0.5).int()
    errors = (recovered != message).sum().item()
    return {
        **row,
        "recovered_bits": "".join(map(str, recovered.tolist())),
        "errors": errors,
        "ber": errors / MESSAGE_SIZE,
        "exact": int(errors == 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--noise-db", type=float, nargs="+", default=[])
    args = parser.parse_args()
    paths = [Path(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error("The holdout manifest must contain unique, nonempty recording IDs.")

    generator = torch.Generator().manual_seed(2026)
    noise_generator = torch.Generator().manual_seed(2027)
    messages = torch.randint(0, 2, (4, MESSAGE_SIZE), generator=generator).to(args.device)
    model = NFTAudio(SEGMENT_SIZE, MESSAGE_SIZE, "noise")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(args.device).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary, torch.inference_mode():
        wave_path = Path(temporary) / "roundtrip.wav"
        rows = [
            row
            for path in paths
            for row in evaluate(model, path, messages, args.device, wave_path, args.noise_db, noise_generator)
        ]
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        key = row.get("condition", "clean"), row.get("decoder", "clean")
        groups.setdefault(key, []).append(row)
    for (condition, decoder), trials in groups.items():
        errors = sum(row["errors"] for row in trials)
        exact = sum(row["exact"] for row in trials)
        bits = len(trials) * MESSAGE_SIZE
        print(f"{condition}/{decoder}: {len(paths)} audio files, {len(trials)} trials, "
              f"BER {errors}/{bits} = {errors/bits:.2%}, exact {exact}/{len(trials)}")


if __name__ == "__main__":
    main()
