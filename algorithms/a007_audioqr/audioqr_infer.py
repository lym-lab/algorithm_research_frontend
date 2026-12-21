"""Embed a 50-bit message in a WAV or extract it from the first complete block."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.io import wavfile

from check_wav_roundtrip import MESSAGE_SIZE, SAMPLE_RATE, SEGMENT_SIZE
from models import NFTAudio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    actions = parser.add_subparsers(dest="action", required=True)
    embed = actions.add_parser("embed")
    embed.add_argument("input", type=Path)
    embed.add_argument("output", type=Path)
    embed.add_argument("--bits", required=True)
    extract = actions.add_parser("extract")
    extract.add_argument("input", type=Path)
    args = parser.parse_args()

    rate, pcm = wavfile.read(args.input)
    if rate != SAMPLE_RATE or pcm.dtype != np.int16 or pcm.ndim != 1 or pcm.size < SEGMENT_SIZE:
        parser.error("Use mono 16-bit PCM WAV at 22,050 Hz with at least 8,192 samples.")
    if args.action == "embed":
        if len(args.bits) != MESSAGE_SIZE or set(args.bits) - {"0", "1"}:
            parser.error("--bits must be a string of exactly 50 binary digits.")
        if args.input.resolve() == args.output.resolve():
            parser.error("Choose a separate output WAV.")

    started = perf_counter()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = NFTAudio(SEGMENT_SIZE, MESSAGE_SIZE, "noise")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(device).eval()
    with torch.inference_mode():
        if args.action == "embed":
            message = torch.tensor([[int(bit) for bit in args.bits]], dtype=torch.float32, device=device)
            marked_pcm = pcm.copy()
            blocks = pcm.size // SEGMENT_SIZE
            for index in range(blocks):
                start = index * SEGMENT_SIZE
                end = start + SEGMENT_SIZE
                block = torch.from_numpy(pcm[start:end]).to(device).float()[None] / 32768
                result = model.embed(block, message)[0, 0]
                marked_pcm[start:end] = (result * 32768).round().clamp(-32768, 32767).short().cpu().numpy()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(args.output, rate, marked_pcm)
            data = {"output": str(args.output), "embedded_blocks": int(blocks)}
        else:
            block = torch.from_numpy(pcm[:SEGMENT_SIZE].copy()).to(device).float()[None, None] / 32768
            scores, _ = model.decoder(block)
            bits = (scores.reshape(MESSAGE_SIZE) >= 0.5).int().tolist()
            data = {"bits": "".join(map(str, bits)), "block": 0}
    print(json.dumps({"action": args.action, "device": device, "runtime_s": round(perf_counter() - started, 2), **data}))


if __name__ == "__main__":
    main()
