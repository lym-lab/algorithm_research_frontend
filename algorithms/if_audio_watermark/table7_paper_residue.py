"""Table 7 reconstruction from equations (8)–(11), with explicit local conventions."""
import argparse
import json
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import numpy as np
from PIL import Image
from table7_fixed import core, pcm, pixels, positions, stream


BITS = 128 * 128
RULES = ("branches", "sign", "block", "neighbors")
LAYOUTS = ("all-blocks", "four-sites")


@dataclass
class Layout:
    blocks: np.ndarray
    sites: np.ndarray
    owner: np.ndarray


def layout(size, name):
    if name == "four-sites":
        blocks, sites = positions(size)
        owner = np.repeat(np.arange(len(blocks)), 4)
    elif name == "all-blocks":
        # Use MATLAB column order and only entire 8x8 blocks of the square prefix.
        q = isqrt(size)
        width = q // 8
        ids = np.arange(width ** 2)
        col, row = np.divmod(ids, width)
        starts = 8 * (row + col * q)
        offsets = np.arange(8)[:, None] + q * np.arange(8)
        blocks = starts[:, None, None] + offsets
        extra = BITS - len(blocks)
        if not 0 < extra <= len(blocks):
            raise ValueError("Expected one or two sites per block for the 20 s clip")
        second = np.arange(extra) * len(blocks) // extra
        owner = np.r_[ids, second]
        sites = np.r_[blocks[:, 3, 3], blocks[second, 5, 5]]
    else:
        raise ValueError(f"Unknown layout: {name}")
    if len(sites) != BITS or np.min(np.diff(np.sort(sites))) <= 2:
        raise ValueError("Expected 16384 distinct write sites with untouched neighbors")
    return Layout(blocks, sites, owner)


def candidates(original, eta, gain):
    threshold = np.floor(eta * (.03 * gain) ** 2) / 4
    return np.minimum(-np.abs(threshold), original), np.maximum(threshold, original)


def to_pcm(value):
    return np.clip(np.rint(value), -32768, 32767)


def snr(host, marked):
    diff = marked - host
    energy = diff @ diff
    return float(10 * np.log10((host @ host) / energy)) if energy else float("inf")


def calibrated_gain(host, loc, original, eta, target_db):
    # Equal prior on the two encrypted branches. Only source audio and target SNR
    # enter the calibration. It does not depend on the logo or on decoding scores.
    samples = host[loc.sites]
    target = (host @ host) * 10 ** (-target_db / 10)

    def error_power(gain):
        zero, one = candidates(original, eta, gain)
        return .5 * sum(np.sum((to_pcm(samples + (value - original)) - samples) ** 2)
                        for value in (zero, one))

    low, high = 0., 32.
    while error_power(high) < target:
        high *= 2
        if high > 32768:
            raise ValueError("Cannot attain the selected SNR budget")
    for _ in range(40):
        mid = (low + high) / 2
        if error_power(mid) <= target:
            low = mid
        else:
            high = mid
    return min((low, high), key=lambda g: abs(error_power(g) - target))


def block_estimates(residue, loc):
    at = loc.sites
    observed = residue[at]
    predicted = (residue[at - 1] + residue[at + 1]) / 2
    block_sum = residue[loc.blocks].sum(axis=(1, 2))
    count = np.bincount(loc.owner)
    remaining = block_sum - np.bincount(loc.owner, weights=observed)
    mean_others = remaining / (64 - count)
    # Estimate the pre-write block mean, replacing every designated site at once.
    eta = (remaining + np.bincount(loc.owner, weights=predicted)) / 64
    return observed, predicted, eta[loc.owner], mean_others[loc.owner]


def branch_decision(observed, predicted, eta, gain):
    zero, one = candidates(predicted, eta, gain)
    dz, do = np.abs(observed - zero), np.abs(observed - one)
    return do < dz, np.minimum(dz, do)


def infer(residue, loc):
    observed, predicted, eta, mean_others = block_estimates(residue, loc)
    # No encoder gain is passed to the reader. Fit one public candidate per clip
    # by the distance of the received final residue to the closer formula branch.
    best = np.inf
    for gain in np.geomspace(1., 8192., 157):
        bits, distances = branch_decision(observed, predicted, eta, gain)
        loss = np.mean(distances ** 2)
        if loss < best:
            best, fitted_gain, closest = loss, float(gain), bits
    return {"branches": closest, "sign": observed > 0,
            "block": observed > mean_others, "neighbors": observed > predicted}, fitted_gain


def embed(host_file, logo_file, key, out, name, target_db, fixed_gain=None, window_factor=2.):
    x = pcm(host_file)
    loc = layout(len(x), name)
    modes, residue, count = core.decompose(x, window_factor)
    original = residue[loc.sites]
    eta = residue[loc.blocks].mean(axis=(1, 2))[loc.owner]
    gain = fixed_gain if fixed_gain is not None else calibrated_gain(x, loc, original, eta, target_db)
    zero, one = candidates(original, eta, gain)
    bits = pixels(logo_file) ^ stream(key)
    modified = residue.copy()
    modified[loc.sites] = np.where(bits, one, zero)
    reconstructed = x + (modified - residue)
    np.testing.assert_allclose(reconstructed, modes + modified, atol=1e-6, rtol=0)
    y = to_pcm(reconstructed)
    out.write_bytes(core.quantized_wav(44100, x, loc.sites, y[loc.sites]))
    if not np.array_equal(y, pcm(out)):
        raise ValueError("Saved PCM differs from the reconstructed signal")
    quant_zero = to_pcm(x[loc.sites] + (zero - original))
    quant_one = to_pcm(x[loc.sites] + (one - original))
    tied = np.flatnonzero(quant_zero == quant_one)
    result = dict(target_db=target_db, gain=gain, snr_db=snr(x, y), imfs=count,
                  blocks=len(loc.blocks), collisions=len(tied), first_collision=int(tied[0]) if len(tied) else -1,
                  clipped=int(np.count_nonzero(np.rint(reconstructed) != y)),
                  residue_rms=float(np.sqrt(np.mean(residue ** 2))))
    # Mechanism controls only. The blind file reader below never receives these
    # arrays, the host, the encoder gain or the true encrypted bits.
    _, redecomposed, _ = core.decompose(y, window_factor)
    stages = (("before", modified), ("pcm_original_modes", residue + (y - x)),
              ("after", redecomposed))
    for stage, r in stages:
        obs, pred, mean, _ = block_estimates(r, loc)
        recovered, _ = branch_decision(obs, pred, mean, gain)
        result[stage + "_known_gain_errors"] = int(np.count_nonzero(recovered != bits))
    delta = y[loc.sites] - x[loc.sites]
    power = delta @ delta
    result["residue_projection"] = float((redecomposed[loc.sites] - original) @ delta / power) if power else None
    return result


def extract(wav, key, out, name, all_rules=False, window_factor=2.):
    y = pcm(wav)
    _, residue, count = core.decompose(y, window_factor)
    decisions, gain = infer(residue, layout(len(y), name))
    mask = stream(key)
    for rule, cipher in decisions.items():
        if rule == "branches" or all_rules:
            path = out if rule == "branches" else out.with_name(f"{out.stem}_{rule}.png")
            image = ((cipher ^ mask).astype(np.uint8) * 255).reshape(128, 128)
            Image.fromarray(image).convert("1").save(path)
    return dict(fitted_gain=gain, imfs=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    writer = modes.add_parser("embed")
    writer.add_argument("host", type=Path)
    writer.add_argument("logo", type=Path)
    writer.add_argument("key")
    writer.add_argument("output", type=Path)
    writer.add_argument("--target-db", type=float, required=True)
    reader = modes.add_parser("extract")
    reader.add_argument("wav", type=Path)
    reader.add_argument("key")
    reader.add_argument("output", type=Path)
    reader.add_argument("--all-rules", action="store_true")
    for p in (writer, reader):
        p.add_argument("--layout", choices=LAYOUTS, default="all-blocks")
        p.add_argument("--window-factor", type=float, choices=(2., 2.5, 3.), default=2.)
    args = parser.parse_args()
    if args.command == "embed":
        stats = embed(args.host, args.logo, args.key, args.output, args.layout, args.target_db,
                      window_factor=args.window_factor)
    else:
        stats = extract(args.wav, args.key, args.output, args.layout, args.all_rules, args.window_factor)
    print(json.dumps(stats, allow_nan=False))
