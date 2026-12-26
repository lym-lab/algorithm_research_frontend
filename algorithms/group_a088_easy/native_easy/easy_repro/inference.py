from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
import torch

from . import VPC_DATASETS, check_suffix
from .data import audio_tensor, read_audio, read_manifest, safe_key, sha256_file
from .model import HOP, RATE, valid_frames
from .training import load_generator, save_torch


def load_calibration(path, checkpoint, beam, channels, device):
    """Read only training-set statistics matched to this generator and RVQ beam."""
    with np.load(path, allow_pickle=False) as data:
        if (data["checkpoint"].item(), data["beam"].item()) != (checkpoint, beam):
            raise ValueError("Residual calibration checkpoint or RVQ beam mismatch")
        center, basis, ref = [data[k] for k in ("center", "basis", "std")]
    if center.shape != (channels,) or ref.shape != (channels,) or basis.shape != (4, channels):
        raise ValueError("Unexpected residual calibration dimensions")
    arrays = (center, basis, ref)
    if not all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays) or (ref <= 0).any():
        raise ValueError("Invalid residual calibration values")
    if not np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-4):
        raise ValueError("Expected orthonormal residual directions")
    return tuple(torch.from_numpy(a).to(device) for a in arrays)


def calibrate_residuals(codes, layers, calibration):
    """Adjust residual statistics halfway toward training values, keeping layer 1."""
    center, basis, ref = calibration
    residual = torch.stack(layers[1:]).sum(0)
    avg = residual.mean(1, keepdim=True)
    offset = ((avg - center) @ basis.T) @ basis
    gain = (ref / (residual.std(1, keepdim=True, unbiased=False) + 1e-6)).clamp(2/3, 1.5)
    return codes - 0.5 * offset + 0.5 * (gain - 1) * (residual - avg)


@torch.inference_mode()
def build_pool(args):
    if args.per_speaker < 1:
        raise ValueError("per-speaker must be positive")
    model = load_generator(args.checkpoint, args.device)
    rows = read_manifest(args.manifest)
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row["audio"])
    if len(groups) < 2:
        raise ValueError("The speaker pool needs at least two distinct speakers")
    speakers = sorted(groups)
    rng = np.random.default_rng(args.seed)
    vectors = []
    for index, speaker in enumerate(speakers, 1):
        choices = groups[speaker]
        paths = rng.choice(choices, min(args.per_speaker, len(choices)), replace=False)
        embeddings = []
        for path in paths:
            audio = read_audio(path)
            tensor = audio_tensor(audio).to(args.device)
            lengths = torch.tensor([len(audio)], device=args.device)
            mask = valid_frames(lengths, tensor.shape[-1] // HOP)
            embeddings.append(model.speaker(model.mel(tensor), mask)[0].cpu())
        vectors.append(torch.stack(embeddings).mean(0))
        if index % 100 == 0 or index == len(speakers):
            print(f"Encoded {index}/{len(speakers)} speakers", flush=True)
    save_torch({"speakers": speakers, "vectors": torch.stack(vectors),
                "checkpoint_sha256": sha256_file(args.checkpoint)}, args.output)


class Anonymizer:
    def __init__(self, args):
        self.model = load_generator(args.checkpoint, args.device)
        self.args = args
        self.checkpoint = sha256_file(args.checkpoint)
        self.pool = None
        self.chunk_samples = getattr(args, "chunk_samples", None)
        self.gaussian_from_pool = getattr(args, "gaussian_from_pool", False)
        self.gaussian_pool_covariance = getattr(args, "gaussian_pool_covariance", False)
        if self.gaussian_pool_covariance and (self.gaussian_from_pool or args.identity != "anon"):
            raise ValueError("Pool covariance requires anonymous identity and a single sampling mode")
        self.rvq_beam_width = getattr(args, "rvq_beam_width", 1)
        if not 1 <= self.rvq_beam_width <= self.model.config.codebook_size:
            raise ValueError("rvq-beam-width must be in [1, codebook_size]")
        self.calibration = None
        calibration = getattr(args, "residual_calibration", None)
        if calibration is not None:
            if self.chunk_samples is not None or args.quantizers != "all" or args.identity != "anon":
                raise ValueError("Residual calibration requires whole-utterance anonymization with all layers")
            self.calibration = load_calibration(calibration, self.checkpoint, self.rvq_beam_width,
                                                self.model.config.channels, args.device)
        if self.chunk_samples is not None and (
            self.chunk_samples < 2 * HOP or self.chunk_samples % (2 * HOP)
        ):
            raise ValueError(f"chunk-samples must be a positive multiple of {2 * HOP}")
        if not 0 <= args.alpha <= 1 or not np.isfinite(args.gaussian_std) or args.gaussian_std < 0 or args.pool_size < 1:
            raise ValueError("alpha, pool-size or gaussian-std out of range")
        if args.identity == "anon":
            if args.pool is None:
                raise ValueError("Anonymous identity requires --pool")
            self.pool = torch.load(args.pool, map_location="cpu", weights_only=True)
            if self.pool["checkpoint_sha256"] != self.checkpoint:
                raise ValueError("Speaker pool and EASY checkpoint do not match")
            vectors = self.pool["vectors"]
            if vectors.shape != (len(self.pool["speakers"]), self.model.config.channels) or not vectors.isfinite().all():
                raise ValueError("Invalid speaker pool")

    def pseudo_speaker(self, key, original_speaker):
        options = [i for i, spk in enumerate(self.pool["speakers"]) if spk != original_speaker]
        if len(options) < self.args.pool_size:
            raise ValueError("Not enough candidate speakers. Use a larger pool or smaller --pool-size")
        seed = hashlib.sha256(f"{self.args.seed}/{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
        indices = rng.choice(options, self.args.pool_size, replace=False)
        vectors = self.pool["vectors"]
        averaged = vectors[indices.tolist()].mean(0)
        if self.gaussian_pool_covariance:
            candidates = vectors[options]
            if len(candidates) < 2:
                raise ValueError("Pool covariance needs at least two eligible speakers")
            # Multiplying by centered rows samples the empirical covariance,
            # including rank-deficient pools, without a dense matrix factorization.
            mu = candidates.mean(0)
            z = torch.from_numpy(rng.standard_normal(len(candidates)).astype(np.float32))
            random = mu + self.args.gaussian_std * (z @ (candidates - mu)) / len(candidates)**0.5
        else:
            random = torch.from_numpy(rng.normal(0, self.args.gaussian_std, size=averaged.shape).astype(np.float32))
            if self.gaussian_from_pool:
                candidates = vectors[options]
                random = candidates.mean(0) + candidates.std(0, unbiased=False) * random
        return (self.args.alpha * averaged + (1 - self.args.alpha) * random)[None].to(self.args.device)

    def decode(self, tensor, lengths, replacement):
        speaker, layers, _, _, _, mask = self.model.encode(tensor, lengths, rvq_beam_width=self.rvq_beam_width)
        if replacement is not None:
            speaker = replacement.expand_as(speaker)
        elif self.args.identity == "zero":
            speaker = torch.zeros_like(speaker)
        if self.args.quantizers == "first":
            layers = layers[:1]
        elif self.args.quantizers == "residual":
            layers = layers[1:]
        codes = torch.stack(layers).sum(0) * mask[..., None]
        if self.calibration is not None:
            if codes.shape[0] != 1 or not mask.all():
                raise ValueError("Residual calibration expects one unpadded sequence of valid frames")
            codes = calibrate_residuals(codes, layers, self.calibration)
        return self.model.decoder(codes, speaker)

    def decode_chunks(self, tensor, samples, replacement):
        size = self.chunk_samples
        hop = size // 2
        margin = (size - hop) // 2
        starts = range(0, samples, hop)
        output = np.empty(samples, dtype=np.float32)
        batch_size = 8
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            lengths = torch.tensor([min(size, samples - start) for start in batch_starts], device=tensor.device)
            chunks = [tensor[:, start:start + size] for start in batch_starts]
            batch = torch.cat([torch.nn.functional.pad(chunk, (0, size - chunk.shape[1])) for chunk in chunks])
            decoded = self.decode(batch, lengths, replacement).cpu().numpy()
            for index, (start, chunk) in enumerate(zip(batch_starts, decoded), offset):
                # Keep the center of overlapping windows and preserve the utterance edges.
                first = 0 if index == 0 else margin
                last = size if index == len(starts) - 1 else hop + margin
                last = min(last, samples - start)
                if first < last:
                    output[start + first:start + last] = chunk[first:last]
        return output

    @torch.inference_mode()
    def render(self, source, destination, key, original_speaker):
        if Path(source).resolve() == destination.resolve():
            raise ValueError("Choose an output path outside the input audio")
        audio = read_audio(source)
        tensor = audio_tensor(audio).to(self.args.device)
        replacement = self.pseudo_speaker(key, original_speaker) if self.args.identity == "anon" else None
        if self.chunk_samples is not None and len(audio) > self.chunk_samples:
            output = self.decode_chunks(tensor, len(audio), replacement)
        else:
            lengths = torch.tensor([len(audio)], device=tensor.device)
            output = self.decode(tensor, lengths, replacement)[0, :len(audio)].cpu().numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Nonfinite generated waveform: {key}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        sf.write(temporary, output, RATE, format="WAV", subtype="PCM_16")
        temporary.replace(destination)


def render_manifest(args):
    rows = read_manifest(args.manifest)
    anonymizer = Anonymizer(args)
    for row in rows:
        anonymizer.render(row["audio"], args.output / f"{row['id']}.wav", row["id"], row["speaker"])
    print(f"Rendered {len(rows)} waveforms")


def kaldi_map(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, value = line.split(maxsplit=1)
        safe_key(key)
        if key in values:
            raise ValueError(f"Repeated utterance {key} in {path}")
        values[key] = value.strip()
    if not values:
        raise ValueError(f"Empty file: {path}")
    return values


def wav_source(value, src, repo):
    if value.endswith("|"):
        stem = src / "wav"
        raise ValueError(f"Materialize piped wav.scp entries as audio files in {stem} before export")
    candidates = ((repo / value), (src / value))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Could not resolve {value!r} for {src.name}")


def vpc_export(args):
    check_suffix(args.suffix)
    repo = args.vpc.resolve()
    data = (repo / args.data).resolve()
    groups = args.dataset or VPC_DATASETS
    sampling_key = getattr(args, "sampling_key", "dataset-utterance")
    if sampling_key not in {"dataset-utterance", "utterance"}:
        raise ValueError(f"Unknown sampling key policy: {sampling_key}")
    anonymizer = Anonymizer(args)
    config = {"checkpoint": anonymizer.checkpoint, "pool": sha256_file(args.pool) if args.pool else None,
              **{key: getattr(args, key) for key in ("identity", "quantizers", "alpha", "pool_size", "gaussian_std", "seed")}}
    if anonymizer.chunk_samples is not None:
        config["chunk_samples"] = anonymizer.chunk_samples
    if anonymizer.gaussian_from_pool:
        config["gaussian_from_pool"] = True
    if anonymizer.gaussian_pool_covariance:
        config["gaussian_pool_covariance"] = True
    if anonymizer.calibration is not None:
        config["residual_calibration_half_v1"] = sha256_file(args.residual_calibration)
    if anonymizer.rvq_beam_width > 1:
        config["rvq_beam_width"] = anonymizer.rvq_beam_width
    if sampling_key == "utterance":
        config["sampling_key"] = sampling_key
    # Validate the selected split metadata before writing any output.
    tasks = []
    for name in groups:
        source = data / name
        target = data / f"{name}{args.suffix}"
        wavs = kaldi_map(source / "wav.scp")
        speakers = kaldi_map(source / "utt2spk")
        if wavs.keys() != speakers.keys():
            raise ValueError(f"wav.scp and utt2spk IDs do not match in {source}")
        run = dict(config, wav_scp=sha256_file(source / "wav.scp"), utt2spk=sha256_file(source / "utt2spk"))
        provenance = target / "easy-run.json"
        if target.exists() and (not provenance.is_file() or json.loads(provenance.read_text(encoding="utf-8")) != run):
            raise ValueError(f"Existing split {target} belongs to another run. Choose a fresh suffix.")
        paths = {}
        for key, value in wavs.items():
            materialized = source / "wav" / f"{key}.wav"
            paths[key] = materialized if value.endswith("|") and materialized.is_file() else wav_source(value, source, repo)
        tasks.append((source, target, paths, speakers, run))
    for source, target, paths, speakers, run in tasks:
        target.mkdir(parents=True, exist_ok=True)
        (target / "easy-run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        lines = []
        for key, path in paths.items():
            output = target / "wav" / f"{key}.wav"
            if not output.is_file():
                sampling_id = key if sampling_key == "utterance" else f"{source.name}/{key}"
                anonymizer.render(path, output, sampling_id, speakers[key])
            lines.append(f"{key} {output.as_posix()}\n")
        for metadata in ("utt2spk", "spk2utt", "spk2gender", "text", "utt2emo", "spk2fold"):
            if (source / metadata).is_file():
                shutil.copyfile(source / metadata, target / metadata)
        scp_temp = target / "wav.scp.part"
        scp_temp.write_text("".join(lines), encoding="utf-8")
        scp_temp.replace(target / "wav.scp")
        print(f"Exported {len(paths)} utterances to {target}", flush=True)
