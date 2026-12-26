"""Compare A053 embedding modes on preprocessed 44.1 kHz PCM16 WAV audio."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import dtcwt
import numpy as np
from scipy import __version__ as scipy_version
from scipy.io import wavfile
from scipy.signal import correlate

from src.compensated_extract import extract_compensated_wav
from src.dtcwt_transform import FRAME_SIZE
from src.henon import HenonKey
from src.watermark import embed_wav, extract_wav


_MODES = {"baseline": None, "margin_0025": 0.025, "margin_0200": 0.2}
_KEY = HenonKey(a=1.4, b=0.3, c=0.2, d=0.4, x0=0.3, y0=0.5)
_ATTACKS = ("awgn_30_db", "mp3_128_kbps", "right_shift_5_samples")
_WATERMARK_SEED = 53
_AWGN_SEED = 532
_MAX_LAG = 2048
_MIN_CORRELATION = 0.8
_SHIFT = 5


def _simulate_attack(source, output, attack, rate, pcm):
    if attack == "awgn_30_db":
        signal = pcm.astype(np.float64)
        noise = np.random.default_rng(_AWGN_SEED).normal(size=pcm.size)
        noise *= np.linalg.norm(signal) / (10**1.5 * np.linalg.norm(noise))
        attacked = np.clip(np.rint(signal + noise), -32768, 32767).astype(np.int16)
        wavfile.write(output, rate, attacked)
    elif attack == "right_shift_5_samples":
        shifted = np.zeros_like(pcm)
        shifted[_SHIFT:] = pcm[:-_SHIFT]
        wavfile.write(output, rate, shifted)
    elif attack == "mp3_128_kbps":
        mp3_roundtrip(source, output, 128)


def mp3_roundtrip(source, output, kbps, *, encoder="libmp3lame"):
    encoded = output.with_suffix(".mp3")
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error"]
    subprocess.run(
        [*ffmpeg, "-i", str(source), "-c:a", encoder, "-b:a", f"{kbps}k", str(encoded)],
        check=True,
    )
    subprocess.run([*ffmpeg, "-i", str(encoded), "-c:a", "pcm_s16le", str(output)], check=True)


def _bit_errors(restored, bits):
    errors = int(np.count_nonzero(restored != bits))
    return {"wrong_bits": errors, "ber_percent": 100 * errors / bits.size}


def _estimate_lag(reference, decoded, rate):
    """Find where a clean, pre-attack reference window starts in decoded audio."""
    end = min(reference.size, decoded.size) - _MAX_LAG
    width = min(rate, end - _MAX_LAG)
    if width < FRAME_SIZE:
        raise ValueError("too few samples to estimate MP3 lag")
    starts = range(_MAX_LAG, end - width + 1, width)
    start = max(starts, key=lambda i: np.std(reference[i : i + width]))
    template = reference[start : start + width].astype(np.float64)
    template -= template.mean()
    window = decoded[start - _MAX_LAG : start + width + _MAX_LAG].astype(np.float64)

    # The zero-mean template removes DC in the numerator. Normalize each
    # candidate by its own centered energy so gain does not bias the lag.
    sums = np.cumsum(window, dtype=np.float64)
    squares = np.cumsum(window**2, dtype=np.float64)
    sums = np.r_[0, sums]
    squares = np.r_[0, squares]
    energy = squares[width:] - squares[:-width] - (sums[width:] - sums[:-width])**2 / width
    scale = np.linalg.norm(template) * np.sqrt(np.maximum(energy, 0))
    numerators = correlate(window, template, mode="valid", method="fft")
    scores = np.divide(numerators, scale, out=np.zeros_like(scale), where=scale > 0)
    best = int(np.argmax(scores))
    return best - _MAX_LAG, float(np.clip(scores[best], -1, 1))


def _decode_pcm(path, pcm, rate, bit_count, alpha, delta=0.2, *, lag=0):
    """Decode at reference frame indices and return the slice of intact frames."""
    payload_samples = bit_count * FRAME_SIZE
    start = max(0, -lag)
    end = min(payload_samples, pcm.size - lag)
    intact = slice((start + FRAME_SIZE - 1) // FRAME_SIZE, end // FRAME_SIZE)
    if intact.start >= intact.stop:
        raise ValueError("no complete payload frames remain")
    covered = pcm[start + lag : end + lag]
    if start == 0 and end == payload_samples:
        wavfile.write(path, rate, covered)
    else:
        # Henon uses the mean of the full payload sequence. Keep the original
        # payload length and frame indices, then exclude padded frames from BER.
        padded = np.zeros(payload_samples, dtype=np.int16)
        padded[start:end] = covered
        wavfile.write(path, rate, padded)
    return extract_wav(path, bit_count, _KEY, alpha=alpha, delta=delta), intact


def _attack_metrics(path, attack, rate, reference, bits, alpha, delta=0.2):
    decoded_rate, decoded = wavfile.read(path)
    if decoded_rate != rate or decoded.ndim != 1 or decoded.dtype != np.int16:
        raise ValueError("attack changed the WAV sample rate or format")

    decode_path = path.with_name("decode.wav")
    raw, raw_frames = _decode_pcm(decode_path, decoded, rate, bits.size, alpha, delta)
    result = _bit_errors(raw[raw_frames], bits[raw_frames])
    result.update(compared_bits=raw_frames.stop - raw_frames.start, decoded_samples=decoded.size)
    if attack == "awgn_30_db":
        return result
    if attack == "right_shift_5_samples":
        lag = _SHIFT
        alignment = {"method": "known_shift", "lag_samples": lag}
    else:
        try:
            lag, score = _estimate_lag(reference, decoded, rate)
        except ValueError as exc:
            result["alignment"] = {"method": "reference_correlation", "unavailable": str(exc)}
            return result
        alignment = {"method": "reference_correlation", "lag_samples": lag, "correlation": score}
        if score < _MIN_CORRELATION or abs(lag) == _MAX_LAG:
            alignment["unavailable"] = "weak correlation or lag reached the search boundary"
            result["alignment"] = alignment
            return result

    aligned, aligned_frames = (
        _decode_pcm(decode_path, decoded, rate, bits.size, alpha, delta, lag=lag) if lag else (raw, raw_frames)
    )
    common = slice(max(raw_frames.start, aligned_frames.start), min(raw_frames.stop, aligned_frames.stop))
    if common.start >= common.stop:
        alignment["unavailable"] = "no complete payload frames shared by the two decodes"
    else:
        alignment.update(
            compared_bits=common.stop - common.start,
            first_bit=common.start,
            direct=_bit_errors(raw[common], bits[common]),
            aligned=_bit_errors(aligned[common], bits[common]),
        )
    result["alignment"] = alignment
    return result


def compensated_metrics(path, bits, alpha, delta, max_shift, *, lag_hint=0, max_tail_loss=None, refine_gain=False, energy_norm=False):
    try:
        result = extract_compensated_wav(
            path, bits.size, _KEY, alpha=alpha, delta=delta, max_shift=max_shift,
            lag_hint=lag_hint, max_tail_loss=max_tail_loss, refine_gain=refine_gain, energy_norm=energy_norm,
        )
    except ValueError as exc:
        return {"unavailable": str(exc)}
    first = result.first_bit
    expected = bits[first : first + result.bits.size]
    return {
        **_bit_errors(result.bits, expected),
        "compared_bits": result.bits.size,
        "first_bit": first,
        "lag_samples": result.lag_samples,
        "gain": result.gain,
        "score": result.score,
    }


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _run_case(job):
    source, output_dir, mode, alpha, delta, blind_shift = job
    margin = _MODES[mode]
    output = output_dir / f"{source.stem}_{mode}.wav"
    result = {
        "track": source.name,
        "mode": mode,
        "calibration_margin": margin,
    }
    try:
        rate, pcm = wavfile.read(source)
        result["input_sha256"] = _sha256(source)
        bit_count = pcm.shape[0] // FRAME_SIZE
        bits = np.random.default_rng(_WATERMARK_SEED).integers(0, 2, size=bit_count, dtype=np.uint8)
        result.update(duration_seconds=pcm.shape[0] / rate, watermark_bits=bit_count)
        start = perf_counter()
        options = {} if margin is None else {"calibrate": True, "calibration_margin": margin}
        embed_wav(source, output, bits, _KEY, alpha=alpha, delta=delta, **options)
        result["embedding_seconds"] = perf_counter() - start
        encoded_rate, marked = wavfile.read(output)
        if encoded_rate != rate or marked.shape != pcm.shape or marked.dtype != pcm.dtype:
            raise ValueError("embedding changed the WAV format or sample count")
        reference = pcm.astype(np.float64)
        diff = reference - marked
        distortion = np.dot(diff, diff)
        result["snr_db"] = (
            float(10 * np.log10(np.dot(reference, reference) / distortion))
            if distortion
            else None
        )
        result["output_wav"] = output.name
        result["output_sha256"] = _sha256(output)
        restored = extract_wav(output, bits.size, _KEY, alpha=alpha, delta=delta)
        result.update(_bit_errors(restored, bits))
    except (ValueError, OSError) as exc:
        result["error"] = str(exc)
        return result

    result["attacks"] = {}
    with TemporaryDirectory() as scratch:
        for attack in _ATTACKS:
            attacked = Path(scratch) / f"{attack}.wav"
            try:
                _simulate_attack(output, attacked, attack, rate, marked)
                metrics = _attack_metrics(attacked, attack, rate, marked, bits, alpha, delta)
                if blind_shift is not None:
                    metrics["blind_compensation"] = compensated_metrics(attacked, bits, alpha, delta, blind_shift)
                result["attacks"][attack] = metrics
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                result["attacks"][attack] = {"error": str(exc)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path, help="preprocessed PCM16 WAV files")
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mode", choices=_MODES, action="append", help="repeat to select modes; default: all")
    parser.add_argument("--alpha", type=float, default=0.2, help="FrCT order; use 0 for the identity control")
    parser.add_argument("--delta", type=float, default=0.2, help="energy quantization step")
    parser.add_argument("--blind-shift", type=int, help="test blind compensation with a shift search up to 64 samples")
    args = parser.parse_args()
    if args.blind_shift is not None and not 0 <= args.blind_shift <= 64:
        parser.error("--blind-shift must be between 0 and 64")
    if not np.isfinite(args.delta) or args.delta <= 0:
        parser.error("--delta must be positive and finite")
    if not np.isfinite(args.alpha):
        parser.error("--alpha must be finite")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len({path.stem for path in args.wav}) != len(args.wav):
        parser.error("input WAV names must be distinct")
    args.output.mkdir(parents=True, exist_ok=False)
    modes = list(dict.fromkeys(args.mode)) if args.mode else _MODES
    jobs = [
        (path, args.output, mode, args.alpha, args.delta, args.blind_shift)
        for path in args.wav for mode in modes
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(_run_case, jobs):
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    try:
        ffmpeg = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True)
        ffmpeg_version = ffmpeg.stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        ffmpeg_version = None
    report = {
        "environment": {
            "python": platform.python_version(),
            "dtcwt": dtcwt.__version__,
            "numpy": np.__version__,
            "scipy": scipy_version,
            "ffmpeg": ffmpeg_version,
        },
        "frame_size_samples": FRAME_SIZE,
        "watermark_seed": _WATERMARK_SEED,
        "watermark_key": asdict(_KEY),
        "awgn_seed": _AWGN_SEED,
        "right_shift_samples": _SHIFT,
        "alpha": args.alpha,
        "mp3_max_lag_samples": _MAX_LAG,
        "mp3_min_correlation": _MIN_CORRELATION,
        "delta": args.delta,
        "a1": 0.16,
        "results": results,
    }
    if args.blind_shift is not None:
        report["blind_shift_samples"] = args.blind_shift
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(any(
        "error" in case or any("error" in attack for attack in case.get("attacks", {}).values())
        for case in results
    ))


if __name__ == "__main__":
    raise SystemExit(main())
