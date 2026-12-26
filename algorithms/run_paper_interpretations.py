"""Test plausible readings of the paper's filter bank and quantized energy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dtcwt.coeffs import qshift
from dtcwt.numpy import Pyramid, Transform1d
from dtcwt.numpy.lowlevel import coldfilt, colifilt
import numpy as np
from scipy.io import wavfile
from scipy.signal import upfirdn

from run_experiments import _KEY, _WATERMARK_SEED, _sha256, compensated_metrics, mp3_roundtrip
from src.dtcwt_transform import FRAME_SIZE, LEVELS
from src.frct import frct_matrix
from src.henon import mask_watermark
from src.watermark import SAMPLE_RATE, _PCM_SCALE, _read_wav


_DELTA = 0.2
_VARIANTS = {
    "current": ("near_sym_a", "qshift_a", 13, 16, 0.2, False),
    "native_padding": ("near_sym_a", "qshift_a", 0, 16, 0.2, False),
    "longer_filters": ("near_sym_b", "qshift_b", 13, 16, 0.2, False),
    "farras_qshift06": ("farras", "qshift_06", 13, 16, 0.2, False),
    "farras_qshifta": ("farras", "qshift_a", 13, 16, 0.2, False),
    "farras_qshiftb": ("farras", "qshift_b", 13, 16, 0.2, False),
    "first_four": ("near_sym_a", "qshift_a", 13, 4, 0.2, False),
    "first_eight": ("near_sym_a", "qshift_a", 13, 8, 0.2, False),
    "first_four_order_zero": ("near_sym_a", "qshift_a", 13, 4, 0.0, False),
    "farras_first_four": ("farras", "qshift_06", 13, 4, 0.2, False),
    "norm_energy": ("near_sym_a", "qshift_a", 13, 16, 0.2, True),
    "norm_energy_pcm": ("near_sym_a", "qshift_a", 13, 16, 0.2, True),
}


def _farras_downsample(samples, coefficients):
    """Periodic analysis convention in Selesnick's 1-D reference."""
    length = len(coefficients)
    half = samples.shape[0] // 2
    shifted = np.roll(samples, -(length // 2), axis=0)
    output = upfirdn(coefficients, shifted, down=2, axis=0)
    output[:output.shape[0] - half] += output[half:]
    return output[:half]


def _farras_operators(signals, path, qshift_name):
    coeffs = np.load(path)
    reference = np.eye(signals.shape[0])
    first_a, first_b = [_farras_downsample(reference, coeffs[key].ravel()) for key in ("h0a", "h0b")]
    for branch, first in (("a", first_a), ("b", first_b)):
        high = _farras_downsample(reference, coeffs[f"h1{branch}"].ravel())
        np.testing.assert_allclose(first.T @ first + high.T @ high, reference, atol=1e-10, rtol=0)
    low = np.empty_like(signals)
    low[::2] = first_a @ signals
    low[1::2] = first_b @ signals
    h0a, h0b, g0a, g0b, *_ = qshift(qshift_name)
    for _ in range(1, LEVELS):
        low = coldfilt(low, h0b, h0a)
    synthesised = np.eye(low.shape[0])
    for _ in range(1, LEVELS):
        synthesised = colifilt(synthesised, g0b, g0a)
    restored = (first_a.T @ synthesised[::2] + first_b.T @ synthesised[1::2]) / 2
    return low, restored


def _operators(family, qshift_name, padding, farras_path):
    basis = np.pad(np.eye(FRAME_SIZE), ((padding, padding), (0, 0)), mode="symmetric")
    if family == "farras":
        low, restored = _farras_operators(basis, farras_path, qshift_name)
    else:
        transform = Transform1d(biort=family, qshift=qshift_name)
        pyramid = transform.forward(basis, nlevels=LEVELS)
        low = pyramid.lowpass
        features = low.shape[0]
        detail = tuple(np.zeros((group.shape[0], features), dtype=complex) for group in pyramid.highpasses)
        restored = transform.inverse(Pyramid(np.eye(features), detail))
    rows = (low[::2] + 1j * low[1::2]).T
    return rows, restored[padding : padding + FRAME_SIZE].T


def _energy(coefficients):
    return np.sum(np.abs(coefficients)**2, axis=1)


def _calibrate_norm(frames, direction, selected, analysis, expected, delta):
    energies = np.sqrt(_energy(selected))
    floor = delta * np.floor(energies / delta)
    quarter_bin = delta * (0.25 + expected / 2)
    distance = energies % delta - quarter_bin
    remaining = np.flatnonzero(np.abs(distance) > 0.05 * delta)
    marked = frames.copy()
    if remaining.size == 0:
        return marked
    frames_subset = frames[remaining]
    directions_subset = direction[remaining]
    coefficient_change = directions_subset @ analysis
    a = _energy(coefficient_change)
    b = np.sum((coefficient_change.conj() * selected[remaining]).real, axis=1)
    c = energies[remaining]**2

    bins = floor[remaining] + delta * np.array([-1, 0, 1])[:, None]
    targets = bins + quarter_bin[remaining]
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.sqrt(b**2 + a * (targets**2 - c))
        gains = np.concatenate(((-b + root) / a, (-b - root) / a))
    nonpositive_target = np.tile(targets <= 0, (2, 1))
    gains[(gains < -1) | ~np.isfinite(gains) | nonpositive_target] = np.inf
    gains = np.take_along_axis(gains, np.argsort(np.abs(gains), axis=0), axis=0)
    resolved = np.zeros(remaining.size, dtype=bool)
    for row in gains:
        indices = np.flatnonzero(~resolved & np.isfinite(row))
        if indices.size == 0:
            continue
        trial = frames_subset[indices] + row[indices, None] * directions_subset[indices]
        pcm = np.rint(trial * _PCM_SCALE)
        valid_range = np.all((pcm >= -_PCM_SCALE) & (pcm < _PCM_SCALE), axis=1)
        rounded = pcm / _PCM_SCALE
        norm = np.sqrt(_energy(rounded @ analysis))
        valid = valid_range & ((norm % delta >= delta / 2) == expected[remaining[indices]])
        chosen = indices[valid]
        marked[remaining[chosen]] = rounded[valid]
        resolved[chosen] = True
    if not np.all(resolved):
        raise ValueError(f"could not calibrate {np.count_nonzero(~resolved)} PCM16 frames")
    return marked


def _embed(frames, expected, analysis, synthesis, matrix, count, norm, delta, calibrate=False):
    coefficients = frames @ analysis
    selected = np.zeros_like(coefficients)
    selected[:, :count] = coefficients[:, :count]
    square_energy = _energy(selected)
    if np.any(square_energy <= 1e-18):
        raise ValueError("selected coefficients have zero energy")
    energy = np.sqrt(square_energy) if norm else square_energy
    targets = delta * (np.floor(energy / delta) + 0.25 + expected / 2)
    multipliers = targets / energy if norm else np.sqrt(targets / energy)
    change = selected @ matrix.conj()
    interleaved = np.empty((len(frames), 2 * change.shape[1]))
    interleaved[:, ::2], interleaved[:, 1::2] = change.real, change.imag
    direction = interleaved @ synthesis
    if calibrate:
        return _calibrate_norm(frames, direction, selected, analysis[:, :count], expected, delta)
    return frames + (multipliers - 1)[:, None] * direction


def _metric(samples, analysis, expected, count, norm, delta):
    n = min(expected.size, samples.size // FRAME_SIZE)
    coeff = samples[:n * FRAME_SIZE].reshape(n, FRAME_SIZE) @ analysis[:, :count]
    energy = _energy(coeff)
    energy = np.sqrt(energy) if norm else energy
    wrong = int(np.count_nonzero((energy % delta >= delta / 2) != expected[:n]))
    return {"wrong_bits": wrong, "compared_bits": n, "ber_percent": 100 * wrong / n if n else None}


def _best_norm_gain(norms, expected, delta):
    """Find the lowest BER available to a constant gain when all bits are known."""
    low, high = 0.8, 1.2
    scaled = 2 * norms / delta
    start = np.floor(scaled / high).astype(int) + 1
    stop = np.ceil(scaled / low).astype(int)
    counts = np.maximum(stop - start, 0)
    total = counts.sum()
    initial_wrong = int(np.count_nonzero(
        (np.floor(scaled / np.nextafter(low, high)).astype(int) % 2) != expected,
    ))
    if total == 0:
        return {"wrong_bits": initial_wrong, "compared_bits": expected.size, "gain": (low + high) / 2}

    rows = np.repeat(np.arange(norms.size), counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    levels = start[rows] + offsets
    crossings = scaled[rows] / levels
    # Just before crossing the integer level, the decoded bit is level % 2.
    changes = np.where(levels % 2 == expected[rows], 1, -1)
    order = np.argsort(crossings)
    locations, indices = np.unique(crossings[order], return_index=True)
    cumulative = np.cumsum(np.add.reduceat(changes[order], indices))
    counts_by_interval = np.r_[initial_wrong, initial_wrong + cumulative]
    position = int(counts_by_interval.argmin())
    bounds = np.r_[low, locations, high]
    gain = float((bounds[position] + bounds[position + 1]) / 2)
    wrong = int(np.count_nonzero((np.floor(scaled / gain).astype(int) % 2) != expected))
    if wrong != counts_by_interval[position]:
        raise ValueError("constant-gain diagnostic disagrees with interval evaluation")
    return {"wrong_bits": wrong, "compared_bits": expected.size, "gain": gain}


def _case(job):
    path, label, farras_path, marked_output = job
    family, qshift_name, padding, count, alpha, norm = _VARIANTS.get(label, _VARIANTS["current"])
    delta = float(label.removeprefix("square_step_")) if label.startswith("square_step_") else _DELTA
    lowpass, synthesis = _operators(family, qshift_name, padding, farras_path)
    matrix = frct_matrix(lowpass.shape[1], alpha, a1=0.16)
    analysis = lowpass @ matrix.T
    audio = _read_wav(path)
    n = audio.size // FRAME_SIZE
    payload = np.random.default_rng(_WATERMARK_SEED).integers(0, 2, size=n, dtype=np.uint8)
    bits = mask_watermark(payload, _KEY)
    output = audio.copy()
    result = {"track": path.name, "sha256": _sha256(path), "variant": label, "delta": delta}
    try:
        output[:n * FRAME_SIZE] = _embed(
            audio[:n * FRAME_SIZE].reshape(n, FRAME_SIZE), bits, analysis, synthesis, matrix, count, norm, delta,
            calibrate=label == "norm_energy_pcm",
        ).ravel()
    except ValueError as exc:
        return {**result, "failure": str(exc)}
    rounded = np.rint(output * _PCM_SCALE)
    clipped = np.clip(rounded, -_PCM_SCALE, _PCM_SCALE - 1).astype(np.int16)
    marked = clipped.astype(np.float64) / _PCM_SCALE
    noise = audio - marked
    result["clipped_samples"] = int(np.count_nonzero(rounded != clipped))
    result["snr_db"] = float(10 * np.log10(np.dot(audio, audio) / np.dot(noise, noise)))
    result["clean"] = _metric(marked, analysis, bits, count, norm, delta)
    result["shift_5"] = _metric(np.pad(marked, (5, 0))[:audio.size], analysis, bits, count, norm, delta)
    with TemporaryDirectory() as folder:
        source, decoded = (Path(folder) / name for name in ("marked.wav", "roundtrip.wav"))
        wavfile.write(source, SAMPLE_RATE, clipped)
        result["marked_sha256"] = _sha256(source)
        if marked_output is not None:
            (marked_output / f"{path.stem}_{label}.wav").write_bytes(source.read_bytes())
        mp3_roundtrip(source, decoded, 128)
        signal = _read_wav(decoded)
        result["mp3_128"] = _metric(signal, analysis, bits, count, norm, delta)
        result["mp3_128_gain_control_0.95"] = _metric(signal / 0.95, analysis, bits, count, norm, delta)
        if label == "norm_energy_pcm":
            frame_count = min(bits.size, signal.size // FRAME_SIZE)
            decoded_frames = signal[:frame_count * FRAME_SIZE].reshape(frame_count, FRAME_SIZE)
            result["mp3_128_best_constant_gain"] = _best_norm_gain(
                np.sqrt(_energy(decoded_frames @ analysis[:, :count])), bits[:frame_count], delta,
            )
        if family == "near_sym_a" and qshift_name == "qshift_a" and padding == 13 and count == 16:
            result["mp3_128_blind_gain"] = compensated_metrics(
                decoded, payload, alpha, delta, 12, energy_norm=norm,
            )
    return result


def _formula_audit():
    # Equation 17 as printed lacks multiplication of floor(E / delta) by delta.
    energy = np.array([0.34, 0.34])
    bits = np.array([0, 1])
    literal_target = np.floor(energy / _DELTA) + _DELTA * (0.25 + bits / 2)
    corrected_target = _DELTA * (np.floor(energy / _DELTA) + 0.25 + bits / 2)
    examples = {"target_as_printed": literal_target.tolist(), "target_with_delta_factor": corrected_target.tolist()}
    for name, target in (("both_equations_as_printed", literal_target), ("only_target_corrected", corrected_target)):
        actual = energy * (energy / target)**2
        examples[name] = {"actual_energy": actual.tolist(), "decoded": (actual % _DELTA >= _DELTA / 2).astype(int).tolist()}
    examples["scheme_with_consistent_multiplier"] = {
        "actual_energy": corrected_target.tolist(), "decoded": (corrected_target % _DELTA >= _DELTA / 2).astype(int).tolist(),
        "decoded_after_gain_1.2": ((1.2**2 * corrected_target) % _DELTA >= _DELTA / 2).astype(int).tolist(),
    }
    # Dense numerical check proves failure is not specific to the example above.
    grid = np.geomspace(0.01, 100, 4096)
    expected = np.tile(np.arange(2), grid.size)
    initial = np.repeat(grid, 2)
    desired = _DELTA * (np.floor(initial / _DELTA) + 0.25 + expected / 2)
    literal = np.floor(initial / _DELTA) + _DELTA * (0.25 + expected / 2)
    actual_energies = {
        "both_as_printed": initial * (initial / literal)**2,
        "only_target_corrected": initial * (initial / desired)**2,
        "target_and_multiplier_corrected": desired,
    }
    examples["numeric_grid_mismatches"] = {
        key: int(np.count_nonzero((values % _DELTA >= _DELTA / 2) != expected))
        for key, values in actual_energies.items()
    }
    examples["numeric_grid_trials"] = expected.size
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--farras", type=Path, help="path to optional Farras coefficient archive")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--variant", choices=(*_VARIANTS, "square_step_0.4", "square_step_1.0", "square_step_2.0"),
                        action="append", help="select interpretations; repeatable")
    parser.add_argument("--marked-output", type=Path, help="optional new output directory for WAVs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists():
        parser.error("--output must be a new file")
    selected = list(dict.fromkeys(args.variant)) if args.variant else [
        label for label, v in _VARIANTS.items() if v[0] != "farras" or args.farras is not None
    ]
    if args.farras is None and any(_VARIANTS.get(label, _VARIANTS["current"])[0] == "farras" for label in selected):
        parser.error("--farras is required for Farras variants")
    if args.marked_output is not None:
        if len({path.stem for path in args.wav}) != len(args.wav):
            parser.error("input WAV names must be distinct")
        args.marked_output.mkdir(parents=True, exist_ok=False)
    jobs = [(path, label, args.farras, args.marked_output) for path in args.wav for label in selected]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_case, jobs))
    report = {
        "paper_doi": "10.1038/s41598-023-45619-w",
        "delta": _DELTA, "seed": _WATERMARK_SEED,
        "formula_audit": _formula_audit(),
        "farras_sha256": _sha256(args.farras) if args.farras else None,
        "variants": {label: _VARIANTS.get(label, _VARIANTS["current"]) for label in selected},
        "results": results,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
