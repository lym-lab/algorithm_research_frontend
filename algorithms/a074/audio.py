"""File inference and independent evaluation for A074."""
import argparse
import json
from pathlib import Path
import re
import sys

import soundfile as sf
import torch
import torch.nn.functional as F
from audio_data import files, read, segment, message, metrics, synth
from model import Watermark, BITS, RATE, distortion


def load(path, device):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    model = Watermark()
    model.load_state_dict(obj["net"])
    if obj["config"]["synthetic"]:
        print("Synthetic smoke-test checkpoint. Not trained on FMA.", file=sys.stderr)
    return model.to(device).eval(), obj["config"]["samples"]


def parse_bits(bits, device):
    if not re.fullmatch("[01]{100}", bits):
        raise ValueError("Expected exactly 100 binary digits")
    return torch.tensor([[2*int(b)-1 for b in bits]], device=device, dtype=torch.float32)


def bitstring(pred):
    return "".join("1" if v else "0" for v in (pred>0).flatten().tolist())


@torch.inference_mode()
def process(net, n, x, msg=None):
    # Repeat the payload in every full block. A short last block is zero padded
    # and trimmed after embedding. Ignore it at extraction if full blocks exist.
    length = x.size(-1)
    if msg is not None:
        out = []
        for chunk in x.split(n, -1):
            out.append(net.embed(segment(chunk, n), msg)[..., :chunk.size(-1)].cpu())
        return torch.cat(out, -1).clamp(-1,1)
    total = 0
    count = max(1, length//n)
    for i in range(count):
        total = total + net.extract(segment(x[..., i*n:(i+1)*n], n))
    return total / count


@torch.inference_mode()
def evaluate(net, n, a):
    paths = files(a.data)[:a.limit] if a.data else [None]*a.limit
    noises = files(a.noise) if a.noise else []
    conditions = [("clean",0), ("gaussian",15), ("gaussian",20), ("fade",0),
                  ("echo",0), ("volume",.1), ("volume",.5), ("lowpass",4000),
                  ("resample",.9), ("median",3)]
    conditions += [("shift", k) for k in [16000,32000] if k<n]
    if n<=16000:
        conditions.append(("shift",n//10))
    if noises:
        conditions.append(("environment",20))
    pairs = []
    if a.pairs:
        if n <= 32000:
            raise ValueError("Combined evaluation needs more than 32000 samples")
        choices = [("gaussian",20), ("fade",0), ("echo",0), ("shift",32000), ("volume",.1)]
        pairs = [(u,v) for u in choices for v in choices]
    totals = {}
    for idx, path in enumerate(paths):
        x = segment(read(path), n).to(a.device) if path else synth(1,n,a.device)
        msg = message(1, a.device)
        y = net.embed(x, msg).clamp(-1,1)
        env = segment(read(noises[idx%len(noises)]), n).to(a.device) if noises else None
        for ops in [(op,) for op in conditions] + pairs:
            z = y
            for kind, level in ops:
                z = distortion(z, kind, level, env)
            result = metrics(x, y, msg, net.extract(z))
            key = "+".join(f"{kind}_{level}" for kind, level in ops)
            sums = totals.setdefault(key, dict.fromkeys(result, 0.))
            for k, v in result.items():
                sums[k] += v / len(paths)
    return dict(source=a.data or "synthetic", count=len(paths), samples=n,
                seed=a.seed, noise=a.noise, conditions=totals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=75)
    commands = p.add_subparsers(dest="mode", required=True)
    e = commands.add_parser("embed")
    e.add_argument("input")
    e.add_argument("output")
    e.add_argument("bits")
    d = commands.add_parser("extract")
    d.add_argument("input")
    v = commands.add_parser("eval")
    group = v.add_mutually_exclusive_group(required=True)
    group.add_argument("--data")
    group.add_argument("--synthetic", action="store_true")
    v.add_argument("--noise")
    v.add_argument("--pairs", action="store_true")
    v.add_argument("--limit", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(4)
    net, n = load(a.checkpoint, a.device)
    torch.manual_seed(a.seed)
    if a.mode == "eval":
        if a.limit < 1:
            p.error("Expected positive limit")
        print(json.dumps(evaluate(net, n, a), indent=2))
        return
    x = read(a.input).to(a.device)
    if x.size(-1) < n:
        print("Short file: padding may reduce accuracy", file=sys.stderr)
    if a.mode == "embed":
        y = process(net, n, x, parse_bits(a.bits, a.device))
        with Path(a.output).open("xb") as stream:
            sf.write(stream, y.flatten().numpy(), RATE, format="WAV", subtype="PCM_16")
    else:
        print(bitstring(process(net, n, x)))


if __name__ == "__main__":
    main()
