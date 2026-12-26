"""Measure A053 frame errors and compare two quantization margins across MP3 encoders."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from run_experiments import _KEY, _WATERMARK_SEED, _estimate_lag, _sha256, compensated_metrics, mp3_roundtrip
from src.compensated_extract import _energies
from src.dtcwt_transform import FRAME_SIZE, LOWPASS_SIZE
from src.frct import frct_matrix
from src.henon import mask_watermark
from src.watermark import SAMPLE_RATE, _read_wav, embed_wav, extract_wav


_DELTA = 0.2
_ALPHA = 0.2
_SEARCH = 12
_PROFILES = {"margin_0200": 0.20, "centered": 0.25}
_ENCODINGS = {
    "lame_128": ("libmp3lame", 128),
    "lame_64": ("libmp3lame", 64),
    "shine_128": ("libshine", 128),
}
_SHINE_GUARDED = "shine_128_guarded"
_SHINE_PADDING = 2048
_SHINE_DELAY = 528
_DECODERS = {
    "refined": {"max_shift": _SEARCH, "refine_gain": True},
    "shine_delay": {"max_shift": _SEARCH, "lag_hint": _SHINE_DELAY, "max_tail_loss": 4},
}
_FRAME_TYPES = ("quiet", "rapid_rms_change", "other")
_CSV_HEADER = (
    "track", "profile", "encoding", "frame_index", "frame_type", "source_rms_dbfs",
    "source_rms_change_db", "marked_energy", "encoded_energy",
    "compensated_energy", "marked_margin", "compensated_margin", "wrong",
)


def _frames(samples, first, end, lag=0):
    return samples[first * FRAME_SIZE + lag : end * FRAME_SIZE + lag].reshape(-1, FRAME_SIZE)


def _frame_types(frames):
    rms = 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    change = np.abs(np.diff(rms, prepend=rms[0]))
    quiet = rms <= np.quantile(rms, 0.25)
    rapid = change >= np.quantile(change, 0.75)
    labels = np.where(quiet, "quiet", np.where(rapid, "rapid_rms_change", "other"))
    return labels, rms, change


def _signed_margin(energy, encrypted):
    centers = _DELTA * (0.25 + 0.5 * encrypted)
    distance = np.abs(np.remainder(energy - centers + _DELTA / 2, _DELTA) - _DELTA / 2)
    return _DELTA / 4 - distance


def _frame_report(source, marked, decoded, encrypted, info, matrix, csv_writer, identifiers):
    first = info["first_bit"]
    end = first + info["compared_bits"]
    source_frames = _frames(source, 0, encrypted.size)
    marked_energy = _energies(_frames(marked, first, end), matrix)
    encoded_energy = _energies(_frames(decoded, first, end, info["lag_samples"]), matrix)
    compensated_energy = encoded_energy / info["gain"]**2
    expected = encrypted[first:end]
    marked_margin = _signed_margin(marked_energy, expected)
    compensated_margin = _signed_margin(compensated_energy, expected)
    wrong = (compensated_energy % _DELTA >= _DELTA / 2) != expected
    if np.count_nonzero(wrong) != info["wrong_bits"]:
        raise ValueError("frame diagnostic does not match blind extraction")
    labels, rms, change = (values[first:end] for values in _frame_types(source_frames))
    residual = np.abs(compensated_energy - marked_energy)
    groups = {}
    for label in _FRAME_TYPES:
        mask = labels == label
        groups[label] = {
            "frames": int(np.count_nonzero(mask)),
            "wrong_bits": int(np.count_nonzero(wrong & mask)),
            "median_absolute_energy_residual": float(np.median(residual[mask])) if np.any(mask) else None,
        }
    cuts = np.quantile(marked_energy, [0.25, 0.50, 0.75])
    quartile = np.digitize(marked_energy, cuts)
    energy_quartiles = [
        {"frames": int(np.count_nonzero(quartile == q)),
         "wrong_bits": int(np.count_nonzero(wrong & (quartile == q)))}
        for q in range(4)
    ]
    if csv_writer is not None:
        csv_writer.writerows(
            (*identifiers, i, label, level, jump, pre, encoded, corrected, before, after, int(failed))
            for i, label, level, jump, pre, encoded, corrected, before, after, failed in zip(
                range(first, end), labels, rms, change, marked_energy, encoded_energy,
                compensated_energy, marked_margin, compensated_margin, wrong, strict=True,
            )
        )
    return {
        "groups": groups,
        "marked_energy_quartile_cutoffs": cuts.tolist(),
        "marked_energy_quartiles": energy_quartiles,
        "median_marked_margin": float(np.median(marked_margin)),
        "median_absolute_energy_residual": float(np.median(residual)),
        "p90_absolute_energy_residual": float(np.quantile(residual, 0.90)),
        "median_marked_margin_for_correct_bits": float(np.median(marked_margin[~wrong])) if np.any(~wrong) else None,
        "median_marked_margin_for_wrong_bits": float(np.median(marked_margin[wrong])) if np.any(wrong) else None,
    }


def _encode_study(path, profile, label, audio, marked_path, marked, bits, encrypted, matrix, writer, decoders):
    destination = marked_path.with_stem(marked_path.stem + f"-{label}")
    mp3_input = marked_path
    encoding = label
    if label == _SHINE_GUARDED:
        encoding = "shine_128"
        mp3_input = destination.with_stem(destination.stem + "-padded")
        sample_rate, pcm = wavfile.read(marked_path)
        wavfile.write(mp3_input, sample_rate, np.pad(pcm, (0, _SHINE_PADDING)))
    encoder, rate = _ENCODINGS[encoding]
    mp3_roundtrip(mp3_input, destination, rate, encoder=encoder)
    if label == _SHINE_GUARDED:
        sample_rate, pcm = wavfile.read(destination)
        wavfile.write(destination, sample_rate, pcm[_SHINE_DELAY : _SHINE_DELAY + marked.size])
    decoded = _read_wav(destination)
    result = {
        "decoded_samples": decoded.size,
        "sample_count_difference": decoded.size - marked.size,
        "blind": compensated_metrics(destination, bits, _ALPHA, _DELTA, _SEARCH),
    }

    trials = [name for name in decoders if name != "shine_delay" or label == "shine_128"]
    if trials:
        estimates = result["experimental_decoders"] = {}
        for name in trials:
            estimate = compensated_metrics(destination, bits, _ALPHA, _DELTA, **_DECODERS[name])
            if "wrong_bits" in estimate:
                estimate["frames"] = _frame_report(
                    audio, marked, decoded, encrypted, estimate, matrix, None,
                    (path.name, profile, label),
                )
            estimates[name] = estimate

    # The reference is used for diagnostics only. It is never passed to the blind extractor.
    try:
        lag, score = _estimate_lag(marked, decoded, SAMPLE_RATE)
    except ValueError as exc:
        result["reference_alignment"] = {"unavailable": str(exc)}
    else:
        result["reference_alignment"] = {"lag_samples": lag, "correlation": score}
        if score >= 0.8:
            first = (max(0, -lag) + FRAME_SIZE - 1) // FRAME_SIZE
            end = min(bits.size, (decoded.size - lag) // FRAME_SIZE)
            if first < end:
                x = _frames(marked, first, end).ravel()
                y = _frames(decoded, first, end, lag).ravel()
                power = np.dot(x, x)
                gain = np.dot(x, y) / power if power else 0.0
                if gain > 0:
                    energy = _energies(_frames(decoded, first, end, lag), matrix) / gain**2
                    result["reference_alignment"].update(
                        gain=float(gain), compared_bits=end - first, first_bit=first,
                        wrong_bits=int(np.count_nonzero((energy % _DELTA >= _DELTA / 2) != encrypted[first:end])),
                    )

    if "wrong_bits" in result["blind"]:
        result["frames"] = _frame_report(
            audio, marked, decoded, encrypted, result["blind"], matrix, writer,
            (path.name, profile, label),
        )
    return result


def _study(path, marked_dir, encodings, csv_dir, profiles, decoders):
    audio = _read_wav(path)
    bits = np.random.default_rng(_WATERMARK_SEED).integers(0, 2, size=audio.size // FRAME_SIZE, dtype=np.uint8)
    encrypted = mask_watermark(bits, _KEY)
    matrix = frct_matrix(LOWPASS_SIZE, _ALPHA, a1=0.16)
    result = {
        "track": path.name, "source_sha256": _sha256(path), "samples": audio.size,
        "watermark_bits": bits.size, "profiles": {},
    }
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for profile in profiles:
            margin = _PROFILES[profile]
            marked_path = folder / f"{path.stem}-{profile}.wav"
            if marked_dir is not None:
                # Leave the archived file untouched and keep transcode artifacts in scratch.
                marked_path.write_bytes((marked_dir / f"{path.stem}_margin_0200.wav").read_bytes())
            else:
                try:
                    embed_wav(path, marked_path, bits, _KEY, calibrate=True, calibration_margin=margin)
                except ValueError as exc:
                    result["profiles"][profile] = {"embedding_rejected": str(exc)}
                    continue
            marked = _read_wav(marked_path)
            if marked.shape != audio.shape:
                raise ValueError(f"marked WAV length differs for {path}")
            clean_restored = extract_wav(marked_path, bits.size, _KEY)
            wrong = int(np.count_nonzero(clean_restored != bits))
            if marked_dir is not None and wrong:
                raise ValueError(f"archived WAV does not match the expected payload for {path}")
            noise = audio - marked
            distortion = np.dot(noise, noise)
            margin_values = _signed_margin(_energies(_frames(marked, 0, bits.size), matrix), encrypted)
            profile_result = {
                "marked_sha256": _sha256(marked_path), "snr_db": float(10 * np.log10(np.dot(audio, audio) / distortion))
                if distortion else None,
                "clean_wrong_bits": wrong,
                "minimum_marked_margin": float(np.min(margin_values)),
                "median_marked_margin": float(np.median(margin_values)),
                "encodings": {},
            }
            for label in encodings:
                args = (path, profile, label, audio, marked_path, marked, bits, encrypted, matrix)
                if csv_dir is None:
                    profile_result["encodings"][label] = _encode_study(*args, None, decoders)
                else:
                    with (csv_dir / f"{path.stem}-{profile}-{label}.csv").open("x", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(_CSV_HEADER)
                        profile_result["encodings"][label] = _encode_study(*args, writer, decoders)
            result["profiles"][profile] = profile_result
    return result


def _worker(job):
    return _study(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path, help="44.1 kHz mono PCM16 WAV files")
    parser.add_argument("--output", type=Path, required=True, help="new directory for reports")
    parser.add_argument("--marked-dir", type=Path, help="use archived <stem>_margin_0200.wav files instead of embedding")
    parser.add_argument("--encoding", action="append", choices=(*_ENCODINGS, _SHINE_GUARDED),
                        help="select encoder settings; repeatable")
    parser.add_argument("--profile", action="append", choices=_PROFILES, help="select embedding modes; repeatable")
    parser.add_argument("--decoder", action="append", choices=_DECODERS, help="add experimental decoder; repeatable")
    parser.add_argument("--frames-csv", action="store_true", help="also write individual frame measurements")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.marked_dir is not None and set(args.profile or ()) - {"margin_0200"}:
        parser.error("--marked-dir only supports the margin_0200 profile")
    if len({path.stem for path in args.wav}) != len(args.wav):
        parser.error("input WAV names must be distinct")
    encodings = tuple(dict.fromkeys(args.encoding)) if args.encoding else tuple(_ENCODINGS)
    args.output.mkdir(parents=True, exist_ok=False)
    csv_dir = None
    if args.frames_csv:
        csv_dir = args.output / "frames"
        csv_dir.mkdir()
    profiles = ("margin_0200",) if args.marked_dir is not None else tuple(dict.fromkeys(args.profile or _PROFILES))
    decoders = tuple(dict.fromkeys(args.decoder or ()))
    jobs = [(path, args.marked_dir, encodings, csv_dir, profiles, decoders) for path in args.wav]
    tracks = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case in pool.map(_worker, jobs):
            tracks.append(case)
            print(f"Measured {case['track']}", flush=True)
    report = {
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "watermark_seed": _WATERMARK_SEED,
        "delta": _DELTA,
        "alpha": _ALPHA,
        "blind_max_shift": _SEARCH,
        "encoding_settings": {
            label: {
                "encoder": _ENCODINGS["shine_128"][0], "kbps": _ENCODINGS["shine_128"][1],
                "tail_padding_samples": _SHINE_PADDING, "trim_leading_samples": _SHINE_DELAY,
            } if label == _SHINE_GUARDED else _ENCODINGS[label]
            for label in encodings
        },
        "archived_embedding": args.marked_dir is not None,
        "experimental_decoder_settings": {name: _DECODERS[name] for name in decoders},
        "tracks": tracks,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
