"""Build a reproducible audio watermark verification table from WAV clips."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from quality import WidebandPESQ
from watermark import WatermarkPipeline
from watermark.baseline import DEFAULT_STRENGTH, MIN_VOTE, SAMPLE_RATE, _read_wav, _write_wav

PAYLOADS = {8: "10100101", 32: "00000000101001011111000011000011"}
ATTACKS = (
    "clean", "gain_minus_6db", "awgn_30db", "awgn_20db",
    "resample_16khz", "mp3_128kbps", "mp3_64kbps", "crop_head_100ms",
)
FIELDS = (
    "sample", "duration_s", "trial", "bits", "strength", "condition", "expected_bits",
    "candidate_bits", "ber", "packet_valid", "payload_recovered",
    "clean_snr_db", "embed_ms", "extract_ms",
    "source_path", "speaker_id", "split", "status", "failure_stage", "error_type",
    "error_message", "marker_match", "checksum_match", "observed_slots", "packet_slots",
    "minimum_votes_per_slot", "minimum_vote_agreement", "pcm16_verified",
    "pesq_wb", "pesq_status", "pesq_error", "decoded_bits", "uncertain_bit_count",
)


def _roundtrip_attack(condition, marked, output, trial):
    signal = _read_wav(marked)
    if condition == "gain_minus_6db":
        modified = signal * 10 ** (-6 / 20)
    elif condition.startswith("awgn_"):
        snr = 30 if condition == "awgn_30db" else 20
        rng = np.random.default_rng(46 + trial)
        noise = rng.standard_normal(len(signal))
        scale = np.sqrt(np.mean(signal ** 2) / np.mean(noise ** 2)) * 10 ** (-snr / 20)
        modified = np.clip(signal + noise * scale, -1, 32767 / 32768)
    elif condition == "resample_16khz":
        modified = resample_poly(resample_poly(signal, 2, 3), 3, 2)[:len(signal)]
    elif condition == "crop_head_100ms":
        modified = signal[SAMPLE_RATE // 10:]
    else:
        compressed = output.with_suffix(".mp3")
        bitrate = "128k" if condition == "mp3_128kbps" else "64k"
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        subprocess.run(
            command + ["-i", str(marked), "-codec:a", "libmp3lame", "-b:a", bitrate, str(compressed)],
            check=True, capture_output=True,
        )
        subprocess.run(
            command + ["-i", str(compressed), "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(output)],
            check=True, capture_output=True,
        )
        return
    _write_wav(output, modified)


CONTROL = "unmarked_control"
DIAGNOSTICS = (
    "marker_match", "checksum_match", "observed_slots", "packet_slots",
    "minimum_votes_per_slot", "minimum_vote_agreement",
)


@dataclass(frozen=True)
class Clip:
    path: Path
    name: str
    source_path: str
    speaker_id: str = ""
    split: str = ""


def load_manifest(path, selected_split=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"path", "speaker_id", "split"}.issubset(reader.fieldnames or ()):
            raise ValueError("manifest.csv 必须包含 path、speaker_id、split。")
        entries = []
        split_by_speaker = {}
        seen_paths = set()
        for number, row in enumerate(reader, 2):
            relative = (row["path"] or "").strip()
            speaker = (row["speaker_id"] or "").strip()
            split = (row["split"] or "").strip()
            if not relative or not speaker or split not in ("train", "val", "test"):
                raise ValueError(f"manifest.csv 第 {number} 行的路径、说话人或划分无效。")
            if split_by_speaker.setdefault(speaker, split) != split:
                raise ValueError(f"说话人 {speaker} 出现在多个数据集划分中。")
            audio = Path(path).parent / relative
            resolved = audio.resolve()
            if resolved in seen_paths:
                raise ValueError(f"manifest.csv 中重复路径：{relative}")
            seen_paths.add(resolved)
            if selected_split is None or selected_split == split:
                entries.append(Clip(audio, row.get("utterance_id") or audio.stem, relative, speaker, split))
    if not entries:
        raise ValueError("manifest.csv 没有符合条件的语音。")
    return entries


def _exception(exc, stage):
    message = str(exc)
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        message = f"{message}\n{exc.stderr.decode(errors='replace').strip()}"
    return {
        "status": "error", "failure_stage": stage,
        "error_type": type(exc).__name__, "error_message": message or repr(exc),
    }


def _assess(outcome, bits, condition):
    candidate = outcome["candidate_bits"]
    marked = condition != CONTROL
    recovered = outcome["verified_watermark"] == bits if marked else None
    result = {
        "status": "ok", "candidate_bits": candidate, "packet_valid": int(outcome["valid"]),
        "decoded_bits": outcome["watermark"], "uncertain_bit_count": outcome["watermark"].count("?"),
        "payload_recovered": int(recovered) if marked else "",
        "ber": sum(a != b for a, b in zip(bits, candidate, strict=True)) / len(bits) if marked else "",
        **{key: outcome[key] for key in DIAGNOSTICS},
    }
    if marked and not recovered:
        reasons = []
        if not outcome["marker_match"]:
            reasons.append("marker_mismatch")
        if not outcome["checksum_match"]:
            reasons.append("checksum_mismatch")
        if outcome["observed_slots"] < outcome["packet_slots"]:
            reasons.append("unobserved_slots")
        if outcome["minimum_vote_agreement"] < MIN_VOTE:
            reasons.append("low_vote_agreement")
        if candidate != bits:
            reasons.append("candidate_differs")
        result.update(
            status="payload_failed", failure_stage="validation", error_type="PayloadNotRecovered",
            error_message=", ".join(reasons) or "packet validation failed",
        )
    if not marked and outcome["valid"]:
        result.update(
            status="unexpected_valid", failure_stage="validation", error_type="FalseAccept",
            error_message="Unmarked control passed packet validation.",
        )
    return result


def run_evaluation(inputs, strengths, trials, workdir, *, conditions=(*ATTACKS, CONTROL), pesq=False):
    quality = WidebandPESQ(pesq)
    for entry in inputs:
        if isinstance(entry, Clip):
            clip = entry
        else:
            path = Path(entry)
            clip = Clip(path, path.stem.replace("_24k", ""), str(path))
        original, read_error = None, None
        try:
            original = _read_wav(clip.path)
        except (OSError, ValueError) as exc:
            read_error = _exception(exc, "read_source")

        for (length, initial_bits), strength, trial in product(PAYLOADS.items(), strengths, range(trials)):
            rng = np.random.default_rng(4600 + trial + length)
            bits = initial_bits if trial == 0 else format(int(rng.integers(0, 2 ** length)), f"0{length}b")
            shared = {
                "sample": clip.name, "source_path": clip.source_path, "speaker_id": clip.speaker_id,
                "split": clip.split, "trial": trial, "bits": length, "strength": strength,
                "duration_s": round(len(original) / SAMPLE_RATE, 3) if original is not None else "",
            }
            pipeline = WatermarkPipeline(strength=strength)
            marked = workdir / "marked.wav"
            embed_error = read_error
            embed_ms = ""
            pcm16_verified = ""
            snr = ""
            score_status, score, score_error = "not_run" if pesq else "not_requested", "", ""
            needs_marked = any(condition != CONTROL for condition in conditions)
            if embed_error is None and needs_marked:
                started = time.perf_counter()
                try:
                    report = pipeline.embed(clip.path, marked, bits)
                    pcm16_verified = int(report["pcm16_verified"])
                except (OSError, ValueError) as exc:
                    embed_error = _exception(exc, "embed")
                embed_ms = round((time.perf_counter() - started) * 1000, 3)
                if embed_error is None and "clean" in conditions:
                    try:
                        saved = _read_wav(marked)
                        residual = original - saved
                        numerator = max(float(np.sum(original ** 2)), 1e-18)
                        denominator = max(float(np.sum(residual ** 2)), 1e-18)
                        snr = round(float(10 * np.log10(numerator / denominator)), 3)
                        score_status, score, score_error = quality.compare(original, saved)
                    except (OSError, ValueError) as exc:
                        embed_error = _exception(exc, "read_marked")

            for condition in conditions:
                if condition == CONTROL and trial != 0:
                    continue
                row = {**shared, "condition": condition, "expected_bits": "" if condition == CONTROL else bits}
                if condition == "clean":
                    row.update(
                        clean_snr_db=snr, embed_ms=embed_ms, pcm16_verified=pcm16_verified,
                        pesq_status=score_status, pesq_wb=score, pesq_error=score_error,
                    )
                prior_error = read_error if condition == CONTROL else embed_error
                if prior_error:
                    yield {**row, **prior_error}
                    continue
                target = clip.path if condition == CONTROL else marked
                if condition not in ("clean", CONTROL):
                    target = workdir / "attacked.wav"
                    try:
                        _roundtrip_attack(condition, marked, target, trial)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        yield {**row, **_exception(exc, "attack")}
                        continue
                started = time.perf_counter()
                try:
                    outcome = pipeline.extract(target, length)
                    row.update(extract_ms=round((time.perf_counter() - started) * 1000, 3))
                    row.update(_assess(outcome, bits, condition))
                except (OSError, ValueError) as exc:
                    row.update(_exception(exc, "extract"))
                yield row


def summary(rows, strengths, conditions):
    for step in strengths:
        print(f"strength={step}")
        for condition in conditions:
            selected = [row for row in rows if row["strength"] == step and row["condition"] == condition]
            field = "packet_valid" if condition == CONTROL else "payload_recovered"
            count = sum(row.get(field, 0) == 1 for row in selected)
            errors = sum(row["status"] == "error" for row in selected)
            measured = [row["ber"] for row in selected if isinstance(row.get("ber"), (int, float))]
            detail = f"mean BER={statistics.mean(measured):.2%}" if measured else "BER unavailable"
            if condition == CONTROL:
                detail = "false accepts"
            if condition == "clean":
                snrs = [row["clean_snr_db"] for row in selected if isinstance(row.get("clean_snr_db"), (int, float))]
                scores = [row["pesq_wb"] for row in selected if row["pesq_status"] == "ok"]
                if snrs:
                    detail += f", mean waveform SNR={statistics.mean(snrs):.2f} dB"
                if any(row["pesq_status"] != "not_requested" for row in selected):
                    detail += f", PESQ measured={len(scores)}/{len(selected)}"
                    if scores:
                        detail += f", mean PESQ-WB={statistics.mean(scores):.4f}"
            print(f"  {condition:20s} {count}/{len(selected)}  {detail}; execution errors={errors}")


def main():
    parser = argparse.ArgumentParser(description="A046 音频水印实验")
    parser.add_argument("clips", type=Path, nargs="*", metavar="WAV")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--strength", type=float, nargs="+", default=[DEFAULT_STRENGTH])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--conditions", nargs="+", choices=(*ATTACKS, CONTROL), default=(*ATTACKS, CONTROL))
    parser.add_argument("--pesq", action="store_true", help="测量 clean 条件下的 16 kHz 宽带 PESQ")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials 须为正整数。")
    if bool(args.clips) == bool(args.manifest) or (args.split is not None and args.manifest is None):
        parser.error("请选择 WAV 路径或 --manifest，--split 只与 --manifest 一起使用。")
    try:
        inputs = load_manifest(args.manifest, args.split) if args.manifest else args.clips
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="a046-eval-") as temporary:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for row in run_evaluation(
                inputs, args.strength, args.trials, Path(temporary),
                conditions=args.conditions, pesq=args.pesq,
            ):
                writer.writerow(row)
                stream.flush()
                rows.append(row)
    print(f"clips={len(inputs)}, rows={len(rows)}")
    summary(rows, args.strength, args.conditions)


if __name__ == "__main__":
    main()
