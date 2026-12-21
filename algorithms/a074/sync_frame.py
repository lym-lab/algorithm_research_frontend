"""Blind alignment for a single 500000-sample A074 frame. No training required."""
from functools import lru_cache
import torch
from model import dwt, idwt, BITS

N = 500000
GUARD = 70000
WIDTH = (N - 2*GUARD)//BITS
GAIN = .004
FFT = 1 << 20


@lru_cache(maxsize=4)
def pilot(device):
    # Opposite signs within each Haar pair keep the low band unchanged.
    gen = torch.Generator().manual_seed(742026)
    p = torch.randint(2, (N//2,), generator=gen).float()*2-1
    p = torch.stack((p, -p), -1).flatten().to(device)
    return p, torch.fft.rfft(p.diff(), n=FFT).conj()


def check(x):
    if x.shape != (1, 1, N):
        raise ValueError("Expected one mono frame of 500000 samples")


@torch.inference_mode()
def embed(net, x, m):
    check(x)
    if m.shape != (1, BITS):
        raise ValueError("Expected one 100-bit payload")
    a, d = dwt(x)
    # Circular extension of the bit stream into both guards.
    idx = ((torch.arange(N//2, device=x.device)*2 - GUARD)//WIDTH) % BITS
    y = idwt(net.encoder(a, m[:, idx]), d)
    return (y + GAIN*x.square().mean().sqrt()*pilot(x.device)[0]).clamp(-1, 1)


def estimate(x):
    check(x)
    spectrum = torch.fft.rfft(x.flatten().diff(), n=FFT)
    corr = torch.fft.irfft(spectrum*pilot(x.device)[1], n=FFT)
    window = torch.cat((corr[-GUARD:], corr[:GUARD+1]))
    return int(window.argmax()) - GUARD


@torch.inference_mode()
def extract(net, x):
    lag = estimate(x)
    start = GUARD + lag
    # Decode only the complete central payload; no missing bits are discarded.
    return net.extract(x[..., start:start+BITS*WIDTH]), lag

def main():
    import argparse
    import soundfile
    from pathlib import Path
    from audio import load, parse_bits, bitstring
    from audio_data import read
    from model import RATE
    p = argparse.ArgumentParser(description="A074 single-frame synchronized watermark")
    p.add_argument("--checkpoint", default="runs/night_2000/best.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cmd = p.add_subparsers(dest="mode", required=True)
    enc = cmd.add_parser("embed")
    enc.add_argument("input")
    enc.add_argument("output")
    enc.add_argument("bits")
    cmd.add_parser("extract").add_argument("input")
    a = p.parse_args()
    torch.set_num_threads(4)
    net, n = load(a.checkpoint, a.device)
    x = read(a.input).to(a.device)
    if n != N or x.size(-1) < N:
        p.error("Use a 500000-sample model and at least 11.34 seconds of audio.")
    x = x[..., :N]
    if a.mode == "embed":
        y = embed(net, x, parse_bits(a.bits, a.device))
        with Path(a.output).open("xb") as f:
            soundfile.write(f, y.flatten().cpu().numpy(), RATE, format="WAV", subtype="PCM_16")
    else:
        pred, lag = extract(net, x)
        print(f"lag_samples={lag}")
        print(bitstring(pred))


if __name__ == "__main__":
    main()
