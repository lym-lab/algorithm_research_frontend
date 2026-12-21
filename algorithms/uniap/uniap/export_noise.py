"""Export trained repeated/random chunks for a controlled playback experiment.

Writes PCM16 only if the generated signal fits the range. Never implicitly
peak-normalize: doing so would change the distortion used in the experiment.
"""
import argparse
import json
from pathlib import Path
import wave
import numpy as np
import torch
from .protocol import file_hash, load_checkpoint
from .torch_uap import repeat_chunk, random_chunk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--pool", type=Path, nargs="*", default=[])
    p.add_argument("--seconds", type=float, default=60.)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        p.error("finite positive duration required")
    torch.manual_seed(args.seed)
    files = [args.checkpoint] + args.pool
    checkpoints = [load_checkpoint(path) for path in files]
    chunks = torch.stack([ckpt["chunk_pcm16"] for ckpt in checkpoints])
    if not torch.isfinite(chunks).all():
        raise ValueError("nonfinite chunk")
    if any(ckpt["config"].get("structure") == "audio-length" for ckpt in checkpoints):
        raise ValueError("playback export expects chunk-based checkpoints")
    count = int(round(16000 * args.seconds))
    if count <= 0:
        p.error("duration rounds to zero samples")
    noise = random_chunk(chunks, count) if args.pool else repeat_chunk(chunks[0], count)
    pcm = np.rint(noise.numpy())
    if pcm.min() < -32768 or pcm.max() > 32767:
        raise ValueError("PCM16 export would clip; rescale explicitly as a separate experiment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.astype("<i2").tobytes())
    args.output.with_suffix(".json").write_text(json.dumps({"samples": count, "sample_rate": 16000,
        "seed": args.seed, "type": "random_chunk" if args.pool else "repeated_chunk",
        "quantization": "round to nearest PCM16, no clipping or normalization",
        "checkpoints_sha256": [file_hash(path) for path in files], "wav_sha256": file_hash(args.output)}, indent=2))


if __name__ == "__main__":
    main()
