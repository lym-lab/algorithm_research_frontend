"""Single-point IF trials with a finer budget grid and reversible global polarity."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import single_point as core
from single_point import np
from point_estimators import estimate, local_midpoint

GAPS = 2 * 1.01 ** np.arange(1020)


def read(path):
    rate, x = core.load_wav(path)
    if rate != 44100 or len(x) != 882000:
        raise ValueError("Expected 20 seconds of mono PCM16 at 44.1 kHz")
    return x


def geometry(x):
    blocks = core.coordinates(len(x), "C")
    idx = blocks[np.arange(core.BITS), (blocks[:, 0, 0] % 939 // 8) % 8, 7]
    proxy = x.copy()
    predicted = core.predict_sites(np.pad(x, 24, mode="edge"), idx + 24, 24)
    proxy[idx] = np.clip(np.rint(predicted), -32768, 32767)
    return blocks, idx, proxy


def model(blocks, idx, proxy, polarity):
    _, residual, _ = core.decompose(polarity * proxy, 2)
    return (proxy[idx] * polarity, residual[idx], residual[blocks].mean(axis=(1, 2)))


def levels(params, gap, polarity):
    host, residue, eta = params
    t = np.where(eta >= 0, gap / 2, gap)
    gain = np.sqrt(4 * t / np.maximum(abs(eta), 1e-12)) / .03
    z, o = core.pair(host, residue, eta, gain, "floor")
    z, o = np.where(polarity == -1, -o, z), np.where(polarity == -1, -z, o)
    return np.clip(z, -32768, 32767), np.clip(o, -32768, 32767)


def choose(x, idx, bits, params, polarity):
    budget = (x @ x) * 10**-3.7
    for gap in GAPS[::-1]:
        z, o = levels(params, gap, polarity)
        value = np.where(bits, o, z)
        if np.all(z < o) and np.sum((value-x[idx])**2) < budget:
            return gap, z, o
    raise ValueError("No collision-free solution under the source SNR budget")


def exact(received, params, polarity):
    # Eliminate candidates cheaply before checking all 4096 sites.
    positions = np.arange(0, core.BITS, 127)
    sample = received[positions]
    subset = tuple(v[positions] for v in params)
    sample_polarity = polarity[positions] if np.ndim(polarity) else polarity
    for gap in GAPS:
        z, o = levels(subset, gap, sample_polarity)
        if np.all((sample == z) | (sample == o)):
            z, o = levels(params, gap, polarity)
            if np.all(o > z) and np.all((received == z) | (received == o)):
                return received == o
    return None


def extract(wav, key, output):
    y = read(wav)
    blocks, idx, proxy = geometry(y)
    for polarity in (1, -1):
        raw = exact(y[idx], model(blocks, idx, proxy, polarity), polarity)
        if raw is not None:
            core.save_png(output, raw ^ core.keystream(key))
            return "exact"
    return extract_attacked(y, idx, proxy, key, output)


def extract_attacked(y, idx, proxy, key, output):
    spectrum = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1/44100)
    high = np.mean(abs(spectrum[(f > 19000) & (f < 20900)])**2)
    middle = np.mean(abs(spectrum[(f > 2500) & (f < 7000)])**2)
    filtered = high < 1e-4 * middle
    amplitude = estimate(y, idx, True) if filtered else y[idx] - proxy[idx]
    core.save_png(output, local_midpoint(amplitude, idx) ^ core.keystream(key))
    return "lowpass" if filtered else "broadband"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wav", type=Path)
    cli.add_argument("key")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(extract(args.wav, args.key, args.output))
