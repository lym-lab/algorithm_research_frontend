"""Run the fixed-crop paper protocol or a separate engineering experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import blake2b
from file_hash import file_digest
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import time

import numpy as np

from quality import WidebandPESQ
from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav
from . import attacks
from .backends import TrialUnavailable, create_backend

FIELDS = (
    "protocol", "backend", "sample", "source_path", "speaker_id", "split", "official_subset",
    "strength", "length_request_s", "duration_s", "crop_start_sample", "crop_seed", "input_samples",
    "bits", "trial", "payload_kind", "payload_seed", "selection_seed", "expected_bits",
    "condition", "attack_family", "attack_seed", "attack_parameters", "attack_applied",
    "before_hz", "intermediate_hz", "after_hz", "before_samples", "after_samples",
    "clipped_samples", "measured_noise_snr_db", "suppressed_samples", "status", "failure_stage",
    "error_type", "error_message", "embedded", "raw_bits", "decoded_bits", "candidate_ber", "bit_accuracy",
    "decoded_known_ber", "erasure_rate", "loss_missing_as_error", "complete_recovery",
    "packet_valid", "crc_match", "marker_match", "observed_slots", "packet_slots", "minimum_vote",
    "minimum_votes_per_slot", "detector_available", "false_accept",
    "requested_bps", "embedded_bps", "recovered_bps", "sync_bits", "crc_bits", "packet_bits",
    "raw_carrier_slots", "redundant_carrier_slots", "full_packet_repeats_theoretical", "used_carriers",
    "snr_db", "pesq_wb", "pesq_status", "pesq_error", "embed_ms", "attack_ms", "extract_ms", "embed_rtf", "extract_rtf",
    "rms_dbfs", "centroid_hz", "band_450_2850_fraction",
    "position_mode", "checkpoint_role", "prediction_confidence",
)


def stable_seed(root, *parts):
    value = json.dumps([root, *parts], ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(blake2b(value, digest_size=8).digest(), "big") & (2**63 - 1)


def load_clips(manifests, subsets=(), split=None, per_speaker=None):
    clips = []
    seen = set()
    quotas = defaultdict(int)
    for path in manifests:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not {"path", "speaker_id", "split"}.issubset(rows.fieldnames or []):
                raise ValueError(f"Invalid manifest fields: {path}")
            for row in rows:
                subset = row.get("official_subset") or "dev-clean"
                speaker = row["speaker_id"]
                if (subsets and subset not in subsets) or (split and row["split"] != split):
                    continue
                if per_speaker and quotas[subset, speaker] >= per_speaker:
                    continue
                audio = Path(path).parent / row["path"]
                sample = row.get("utterance_id") or audio.stem
                identity = (subset, sample)
                if identity in seen:
                    raise ValueError(f"Duplicate utterance identifier: {identity}")
                seen.add(identity)
                quotas[subset, speaker] += 1
                clips.append((audio, dict(sample=sample, source_path=row["path"], speaker_id=speaker,
                                          split=row["split"], official_subset=subset)))
    if not clips:
        raise ValueError("No matching manifest rows.")
    return clips


def payloads(root, sample, length, seconds, trials, special):
    seen = set()
    for index in range(trials):
        key = stable_seed(root, "payload", sample, length, seconds, index)
        rng = random.Random(key)
        while True:
            message = format(rng.getrandbits(length), f"0{length}b")
            if message not in seen:
                break
        seen.add(message)
        yield index, "random", key, message
    if special:
        patterns = ("0" * length, "1" * length, ("01" * length)[:length])
        for index, (kind, message) in enumerate(zip(("zeros", "ones", "alternating"), patterns), trials):
            yield index, kind, None, message


def get_segment(original, seconds, seed):
    if seconds == "full":
        return original, 0
    count = round(float(seconds) * SAMPLE_RATE)
    if len(original) < count:
        raise TrialUnavailable("source_too_short", f"Requested {count} samples, available {len(original)}.")
    offset = random.Random(seed).randrange(len(original) - count + 1)
    return original[offset:offset + count], offset


def audio_features(samples):
    energy = np.mean(samples ** 2)
    fft_power = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    frequency = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
    denominator = max(np.sum(fft_power), 1e-20)
    band = (frequency >= 450) & (frequency < 2850)
    return {"rms_dbfs": float(10 * np.log10(max(energy, 1e-20))),
            "centroid_hz": float(np.sum(fft_power * frequency) / denominator),
            "band_450_2850_fraction": float(np.sum(fft_power[band]) / denominator)}


def faults(exc, stage, default="error"):
    info = str(exc)
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        info += "\n" + exc.stderr.decode(errors="replace").strip()
    return {"status": getattr(exc, "status", default), "failure_stage": stage,
            "error_type": type(exc).__name__, "error_message": info}


def decode_metrics(result, expected, length, is_control, detector):
    raw, decoded = result.get("candidate_bits"), result["watermark"]
    if (len(decoded) != length or any(bit not in "01?" for bit in decoded)
            or (raw is not None and (len(raw) != length or any(bit not in "01" for bit in raw)))):
        raise ValueError("Decoder delivered malformed bit strings.")
    packet = result.get("valid")
    output = {
        "raw_bits": raw, "decoded_bits": decoded, "erasure_rate": decoded.count("?") / length,
        "packet_valid": None if packet is None else int(packet), "crc_match": result.get("checksum_match"),
        "marker_match": result.get("marker_match"), "observed_slots": result.get("observed_slots"),
        "packet_slots": result.get("packet_slots"), "minimum_vote": result.get("minimum_vote_agreement"),
        "minimum_votes_per_slot": result.get("minimum_votes_per_slot"), "status": "ok",
        "prediction_confidence": result.get("confidence"),
    }
    if is_control:
        if detector and packet is not None:
            output["false_accept"] = int(packet)
            if packet:
                output["status"] = "false_accept"
        return output
    errors = sum(a != b for a, b in zip(expected, raw)) if raw is not None else None
    known = [(a, b) for a, b in zip(expected, decoded) if b != "?"]
    exact = decoded == expected and (packet is True if detector else True)
    output.update(
        candidate_ber=None if errors is None else errors / length,
        bit_accuracy=None if errors is None else 1 - errors / length,
        decoded_known_ber=sum(a != b for a, b in known) / len(known) if known else None,
        loss_missing_as_error=sum(a != b for a, b in zip(expected, decoded)) / length,
        complete_recovery=int(exact), status="ok" if exact else "payload_failed",
    )
    return output


def evaluate_trial(shared, conditions, backend, source, original, message, work, quality, blocked):
    marked, attacked = work / "marked.wav", work / "attacked.wav"
    embed_error = blocked
    embed_ms, saved = None, None
    embed_report = {}
    if embed_error is None and any(condition != attacks.CONTROL for condition in conditions):
        tick = time.perf_counter()
        try:
            marked.unlink(missing_ok=True)
            embed_report = backend.embed(source, marked, message, shared["selection_seed"], len(original))
            saved = _read_wav(marked)
            if len(saved) != len(original):
                raise ValueError("Saved PCM16 has changed sample count.")
        except (OSError, ValueError, RuntimeError, ImportError, NotImplementedError) as exc:
            embed_error = faults(exc, "embed")
        embed_ms = (time.perf_counter() - tick) * 1000
    actual_duration = shared.get("duration_s")
    if embed_error is not None:
        embed_report = {}
    for name in conditions:
        is_control = name == attacks.CONTROL
        attack = attacks.plan(name, stable_seed(shared["crop_seed"], "attack", shared["trial"], name))
        params = attack.metadata()
        params["attack_parameters"] = json.dumps(params["attack_parameters"], sort_keys=True)
        row = {**shared, **params, "attack_applied": 0, "detector_available": int(backend.detection),
               "expected_bits": "" if is_control else message}
        if not is_control and actual_duration:
            row.update(requested_bps=len(message) / actual_duration,
                       embedded_bps=len(message) / actual_duration if embed_error is None else 0,
                       recovered_bps=0, embedded=int(embed_error is None),
                       complete_recovery=0, loss_missing_as_error=1,
                       used_carriers=embed_report.get("used_carriers"))
        if name == "clean":
            row.update(embed_ms=embed_ms, embed_rtf=embed_ms / (1000 * actual_duration) if embed_ms is not None else None)
            if embed_error is None:
                residual = original - saved
                row["snr_db"] = float(10 * np.log10(max(np.dot(original, original), 1e-18)
                                                   / max(np.dot(residual, residual), 1e-18)))
                state, score, reason = quality.compare(original, saved)
                row.update(pesq_status=state, pesq_wb=score, pesq_error=reason)
            else:
                row["pesq_status"] = "not_run"
        if not is_control:
            row.update(embedded=int(embed_error is None), complete_recovery=0, loss_missing_as_error=1)
        problem = blocked if is_control else embed_error
        if problem:
            yield {**row, **problem}
            continue
        if is_control and not backend.detection:
            yield {**row, "status": "detector_unavailable"}
            continue
        target, samples = (source, original) if is_control else (marked, saved)
        attack_started = time.perf_counter()
        try:
            processed, actual = attacks.apply(attack, target, attacked, samples)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            row["attack_ms"] = (time.perf_counter() - attack_started) * 1000
            yield {**row, **faults(exc, "attack")}
            continue
        row.update(attack_applied=1, attack_ms=(time.perf_counter() - attack_started) * 1000, **actual)
        tick = time.perf_counter()
        try:
            decoded = backend.extract(processed, len(message), shared["selection_seed"])
            extract_ms = (time.perf_counter() - tick) * 1000
            row.update(extract_ms=extract_ms, extract_rtf=extract_ms / (1000 * actual_duration))
            row.update(decode_metrics(decoded, message, len(message), is_control, backend.detection))
        except (OSError, ValueError, RuntimeError, ImportError, NotImplementedError) as exc:
            extract_ms = (time.perf_counter() - tick) * 1000
            row.update(extract_ms=extract_ms, extract_rtf=extract_ms / (1000 * actual_duration))
            capacity = backend.capacity(len(message), actual["after_samples"])
            classification = "capacity_short" if (
                "raw_carrier_slots" in capacity and capacity["raw_carrier_slots"] < capacity["packet_bits"]
            ) else "error"
            yield {**row, **faults(exc, "extract", classification)}
            continue
        if not is_control and row["complete_recovery"]:
            row["recovered_bps"] = len(message) / actual_duration
        yield row


def write_rows(config, clips, backends, output):
    quality = WidebandPESQ(config["pesq"])
    count = 0
    statuses = defaultdict(int)
    with tempfile.TemporaryDirectory(prefix="a046-stage3-") as directory, output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        work = Path(directory)
        source = work / "source.wav"
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for path, clip in clips:
            try:
                original, error = _read_wav(path), None
            except (OSError, ValueError) as exc:
                original, error = None, faults(exc, "read_source")
            for seconds in config["duration_s"]:
                crop_seed = stable_seed(config["seed"], clip["sample"], "crop", seconds)
                blocked = error
                if not blocked:
                    try:
                        segment, offset = get_segment(original, seconds, crop_seed)
                    except TrialUnavailable as exc:
                        blocked = faults(exc, "crop")
                if blocked:
                    segment, offset, features = None, None, {}
                else:
                    _write_wav(source, segment)
                    features = audio_features(segment)
                for strength, backend in backends.items():
                    for length in config["payload_bits"]:
                        shared = dict(clip, **features, protocol=config["name"], backend=config["backend"],
                                      strength=strength, length_request_s=seconds, crop_seed=crop_seed,
                                      crop_start_sample=offset, bits=length,
                                      position_mode=config.get("position_mode", "fixed") if config["backend"] == "discretewm_lite" else None,
                                      checkpoint_role=config.get("checkpoint_role"))
                        if segment is not None:
                            shared.update(duration_s=len(segment) / SAMPLE_RATE, input_samples=len(segment))
                            shared.update(backend.capacity(length, len(segment)))
                        for index, kind, key, message in payloads(
                            config["seed"], clip["sample"], length, seconds, config["random_payloads"], config["special"]
                        ):
                            trial = dict(shared, trial=index, payload_kind=kind, payload_seed=key,
                                         selection_seed=stable_seed(crop_seed, "position", length, index))
                            conditions = [name for name in config["attacks"]
                                          if index == 0 or name != attacks.CONTROL]
                            for row in evaluate_trial(trial, conditions, backend, source, segment,
                                                      message, work, quality, blocked):
                                writer.writerow(row)
                                statuses[row["status"]] += 1
                                count += 1
                stream.flush()
    return {"rows": count, "clips": len(clips), "statuses": dict(statuses)}


def validate_config(config):
    if (not config["payload_bits"] or not config["duration_s"] or not config["strengths"]
            or len(set(config["attacks"])) != len(config["attacks"])
            or not config["attacks"] or any(name not in attacks.ATTACKS for name in config["attacks"])
            or any(not isinstance(length, int) or not 1 <= length <= 512 for length in config["payload_bits"])
            or not 1 <= config["random_payloads"] <= 2 ** min(config["payload_bits"])):
        raise ValueError("Invalid, empty or duplicate experiment configuration.")
    if any(second != "full" and not 0 < float(second) <= 90 for second in config["duration_s"]):
        raise ValueError("Experiment durations must be 0 to 90 seconds or full.")


def file_digest_open(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def version_metadata():
    packages = {}
    for name in ("numpy", "scipy", "pesq", "torch", "wavmark", "Flask", "waitress"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        ffmpeg = None
    return {"python": platform.python_version(), "system": platform.platform(), "packages": packages, "ffmpeg": ffmpeg}


def main(argv=None, *, backend_factory=None):
    backend_factory = backend_factory or create_backend
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", action="append", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-role", choices=("formal", "smoke"))
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--model-revision")
    parser.add_argument("--position-mode", choices=("fixed", "localized"))
    parser.add_argument("--payload-bits", type=int, action="append")
    parser.add_argument("--condition", choices=attacks.ATTACKS, action="append")
    parser.add_argument("--backend", choices=("baseline", "qim_extended", "discretewm_lite", "wavmark"))
    parser.add_argument("--per-speaker", type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.backend is not None:
        config["backend"] = args.backend
    if args.position_mode is not None:
        config["position_mode"] = args.position_mode
    config["checkpoint_role"] = args.checkpoint_role
    if args.payload_bits:
        config["payload_bits"] = args.payload_bits
    if args.condition:
        config["attacks"] = args.condition
    if args.per_speaker is not None:
        if args.per_speaker < 1:
            parser.error("--per-speaker must be positive.")
        config["per_speaker"] = args.per_speaker
    validate_config(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifests = args.manifest or [Path(path) for path in config["manifests"]]
    meta = {"config": config, "input_manifests": [str(path) for path in manifests], "versions": version_metadata(),
            "model_revision": args.model_revision, "device_request": os.environ.get("DISCRETEWM_DEVICE", "auto")}
    audit_path = args.out.with_suffix(".run.json")
    tick = time.perf_counter()
    try:
        is_lite = config["backend"] == "discretewm_lite"
        if is_lite and config.get("require_checkpoint_role") and not args.checkpoint_role:
            raise ValueError("Supply --checkpoint-role formal or smoke for the Member A run.")
        if is_lite and args.checkpoint_role == "formal" and not (args.checkpoint_sha256 and args.model_revision):
            raise ValueError("Formal Member A evaluation needs the agreed checkpoint SHA256 and source revision.")
        if args.checkpoint is not None:
            meta["checkpoint_sha256"] = file_digest_open(args.checkpoint)
            if args.checkpoint_sha256 and meta["checkpoint_sha256"] != args.checkpoint_sha256.lower():
                raise ValueError("Checkpoint SHA256 mismatch.")
        strengths = config["strengths"] if config["backend"] in ("baseline", "qim_extended") else [None]
        backends = {strength: backend_factory(config["backend"], strength, args.checkpoint,
                                            config.get("position_mode", "fixed")) for strength in strengths}
        if is_lite and args.checkpoint_role:
            meta["checkpoint_metadata"] = backends[None].checkpoint_metadata(args.checkpoint_role)
        clips = load_clips(manifests, config.get("subsets", ()), config.get("split"), config.get("per_speaker"))
        meta["input_manifest_sha256"] = {str(path): file_digest_open(path) for path in manifests}
        report = write_rows(config, clips, backends, args.out)
        meta.update(report, status="complete")
    except (ImportError, OSError, RuntimeError, ValueError, NotImplementedError) as exc:
        meta.update(faults(exc, "run_initialization_or_output", "blocked"))
    meta["elapsed_sec"] = round(time.perf_counter() - tick, 3)
    audit_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in meta.items() if key not in ("config", "versions")},
                     ensure_ascii=False, indent=2))
    return 0 if meta["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
