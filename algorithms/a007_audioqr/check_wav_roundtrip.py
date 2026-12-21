"""Check an AudioQR checkpoint by embedding and decoding a saved PCM WAV."""

import argparse
from pathlib import Path

import torch
from scipy.io import wavfile

from models import NFTAudio


SAMPLE_RATE = 22050
SEGMENT_SIZE = 8192
MESSAGE_SIZE = 50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("output_wav", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.input_wav.resolve() == args.output_wav.resolve():
        parser.error("Use a separate output path to preserve the input WAV.")

    sample_rate, pcm = wavfile.read(args.input_wav)
    if sample_rate != SAMPLE_RATE or pcm.dtype.name != "int16" or pcm.ndim != 1:
        parser.error("The input must be mono 22,050 Hz, signed 16-bit PCM.")
    if pcm.size < SEGMENT_SIZE:
        parser.error(f"The input must have at least {SEGMENT_SIZE} samples.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NFTAudio(SEGMENT_SIZE, MESSAGE_SIZE, "noise")
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    generator = torch.Generator().manual_seed(1234)
    message = torch.randint(0, 2, (1, MESSAGE_SIZE), generator=generator).to(args.device)
    audio = torch.from_numpy(pcm[:SEGMENT_SIZE].copy()).to(args.device).float()[None] / 32768

    with torch.inference_mode():
        encoded = model.embed(audio, message.float())
        encoded_pcm = (encoded[0, 0] * 32768).round().clamp(-32768, 32767).short()
        args.output_wav.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(args.output_wav, SAMPLE_RATE, encoded_pcm.cpu().numpy())

        _, saved_pcm = wavfile.read(args.output_wav)
        saved = torch.from_numpy(saved_pcm).to(args.device).float()[None, None] / 32768
        probabilities, _ = model.decoder(saved)
        decoded = probabilities.reshape_as(message) >= 0.5
        errors = (decoded != message).sum().item()

    print(f"Expected:  {''.join(map(str, message[0].tolist()))}")
    print(f"Recovered: {''.join(map(str, decoded[0].int().tolist()))}")
    print(f"BER:       {errors}/{MESSAGE_SIZE} ({errors / MESSAGE_SIZE:.1%})")


if __name__ == "__main__":
    main()
