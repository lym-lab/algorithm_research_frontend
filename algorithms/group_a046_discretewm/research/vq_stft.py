"""Independent spectral VQ experiment. It does not use Member A's model."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from file_hash import file_digest
import json
from pathlib import Path
from random import Random
import tempfile

import numpy as np
from scipy.signal import stft, istft
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from experiments.run import get_segment, load_clips, payloads, stable_seed
from quality import WidebandPESQ
from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav

FFT_SIZE, HOP, CHANNELS, CODEWORDS = 400, 80, 32, 128
EPSILON = 1e-12


def spectrum(signal):
    _, _, transform = stft(signal, fs=SAMPLE_RATE, window="hann", nperseg=FFT_SIZE,
                           noverlap=FFT_SIZE-HOP, nfft=FFT_SIZE, boundary="zeros", padded=True)
    return transform.T


def overlap_add(magnitude, phase, count):
    _, signal = istft((magnitude * phase).T, fs=SAMPLE_RATE, window="hann", nperseg=FFT_SIZE,
                      noverlap=FFT_SIZE-HOP, nfft=FFT_SIZE, boundary=True)
    return signal[:count]


def features(magnitude):
    scale = np.maximum(np.linalg.norm(magnitude, axis=1, keepdims=True), EPSILON)
    normalized = magnitude / scale
    bands = np.stack([band.mean(axis=1) for band in np.array_split(normalized, CHANNELS, axis=1)], axis=1)
    return normalized, scale, bands


def fit_codebook(clips, seed):
    rng = np.random.default_rng(seed)
    magnitudes = []
    for path, _ in clips:
        samples = _read_wav(path)
        selected = np.abs(spectrum(samples))
        eligible = np.flatnonzero(np.linalg.norm(selected, axis=1) > 1e-4)
        choose = rng.choice(eligible, min(220, len(eligible)), replace=False)
        magnitudes.append(selected[choose])
    mags, _, pooled = features(np.concatenate(magnitudes))
    fit = MiniBatchKMeans(n_clusters=CODEWORDS, batch_size=512, n_init=3, random_state=seed).fit(pooled)
    assigned = fit.predict(pooled)
    prototypes = []
    for index, center in enumerate(fit.cluster_centers_):
        collected = mags[assigned == index]
        prototypes.append(collected.mean(axis=0) if len(collected) else mags[np.argmin(np.linalg.norm(pooled - center, axis=1))])
    counts = np.bincount(assigned, minlength=CODEWORDS)
    metadata = {
        "input_speakers": sorted({row["speaker_id"] for _, row in clips}),
        "train_utterances": len(clips), "training_frames": len(mags), "clusters": CODEWORDS,
        "features": CHANNELS, "clusters_used": int(np.count_nonzero(counts)), "code_counts": counts.tolist(),
        "code_perplexity": float(np.exp(-np.sum((counts[counts > 0] / len(mags)) * np.log(counts[counts > 0] / len(mags))))),
        "inertia": float(fit.inertia_), "mini_batch_steps": fit.n_steps_, "epochs": fit.n_iter_,
    }
    return fit.cluster_centers_, np.asarray(prototypes), metadata


def positions(frame_count, length, seed):
    possible = range(6, frame_count - 6, 5)
    return np.array(sorted(Random(seed).sample(possible, length)))


def recover(signal, centers, length, seed):
    _, _, covariates = features(np.abs(spectrum(signal)))
    indices = positions(len(covariates), length, seed)
    recovered = cdist(covariates[indices], centers, "sqeuclidean").argmin(axis=1)
    return "".join(str(index % 2) for index in recovered)


def measured_snr(source, processed):
    return float(10 * np.log10(max(np.dot(source, source), 1e-18) /
                              max(np.sum((source - processed) ** 2), 1e-30)))


def experiment(clips, centers, prototypes, seed, out):
    quality = WidebandPESQ(True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="a046-spectral-vq-") as directory:
        temp = Path(directory) / "actual.wav"
        for path, clip in clips:
            crop_seed = stable_seed(seed, clip["sample"], "vq_crop")
            signal, offset = get_segment(_read_wav(path), 1, crop_seed)
            transform = spectrum(signal)
            magnitude, phase = np.abs(transform), np.exp(1j * np.angle(transform))
            reconstructed = overlap_add(magnitude, phase, len(signal))
            _write_wav(temp, reconstructed)
            reread = _read_wav(temp)
            common = {**clip, "crop_seed": crop_seed, "crop_start_sample": offset, "duration_s": 1}
            rows.append(dict(common, method="stft_roundtrip", context="all", trial=0,
                             snr_db=measured_snr(signal, reread),
                             max_abs_float_error=float(np.max(np.abs(signal-reconstructed))),
                             pcm_exact=int(np.array_equal(signal, reread))))
            _, scale, covariates = features(magnitude)
            distances = cdist(covariates, centers, "sqeuclidean")
            original_indices = distances.argmin(axis=1)
            for trial, _, payload_seed, bits in payloads(seed, clip["sample"], 32, 1, 3, False):
                pos_seed = stable_seed(seed, clip["sample"], "vq_positions", trial)
                indices = positions(len(covariates), len(bits), pos_seed)
                expected = np.asarray(list(map(int, bits)))
                for method in ("nearest_same_parity", "random_same_parity"):
                    rng = np.random.default_rng(stable_seed(seed, clip["sample"], trial, method))
                    watermarked_indices = original_indices.copy()
                    for frame, bit in zip(indices, expected):
                        if original_indices[frame] % 2 != bit:
                            eligible = np.arange(bit, CODEWORDS, 2)
                            watermarked_indices[frame] = (
                                eligible[np.argmin(distances[frame, eligible])] if method == "nearest_same_parity"
                                else rng.choice(eligible)
                            )
                    token_before = watermarked_indices[indices] % 2
                    magnitudes = prototypes[watermarked_indices] * scale
                    for context in ("keep_original_unmasked", "quantize_all_frames"):
                        if context == "keep_original_unmasked":
                            used = magnitude.copy()
                            used[indices] = magnitudes[indices]
                        else:
                            used = magnitudes
                        synthesized = overlap_add(used, phase, len(signal))
                        _write_wav(temp, synthesized)
                        actual = _read_wav(temp)
                        candidate = recover(actual, centers, len(bits), pos_seed)
                        result, pesq, problem = quality.compare(signal, actual)
                        rows.append(dict(
                            common, method=method, context=context, trial=trial, payload_seed=payload_seed,
                            position_seed=pos_seed, expected_bits=bits, candidate_bits=candidate,
                            token_ber=float(np.mean(token_before != expected)),
                            reread_ber=sum(a != b for a, b in zip(candidate, bits)) / len(bits),
                            complete_recovery=int(candidate == bits), snr_db=measured_snr(signal, actual),
                            pesq_status=result, pesq_wb=pesq, pesq_error=problem,
                        ))
                        if not (out / "example_marked.wav").exists() and method == "nearest_same_parity" and context.startswith("keep"):
                            _write_wav(out / "example_original.wav", signal)
                            _write_wav(out / "example_marked.wav", actual)
                            (out / "example.json").write_text(json.dumps({
                                "sample": clip["sample"], "position_seed": pos_seed,
                                "expected": bits, "reread": candidate,
                            }, indent=2)+"\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=459)
    parser.add_argument("--extract-audio", type=Path)
    parser.add_argument("--codebook", type=Path)
    args = parser.parse_args()
    if args.extract_audio is not None:
        if args.codebook is None:
            parser.error("--codebook required for independent WAV extraction.")
        with np.load(args.codebook, allow_pickle=False) as data:
            candidate = recover(_read_wav(args.extract_audio), data["centers"], 32, args.seed)
        print(candidate)
        return
    if args.train is None or args.test is None or args.out is None:
        parser.error("Training, testing and output paths required.")
    args.out.mkdir(exist_ok=True, parents=True)
    train = load_clips([args.train], split="train", per_speaker=6)
    clips = load_clips(args.test, split="test", per_speaker=1)
    if {r["speaker_id"] for _, r in train} & {r["speaker_id"] for _, r in clips}:
        raise ValueError("Train and test speakers overlap.")
    centers, prototypes, description = fit_codebook(train, args.seed)
    codebook = args.out / "codebook.npz"
    np.savez_compressed(codebook, centers=centers, prototypes=prototypes)
    with codebook.open("rb") as stream:
        description["codebook_sha256"] = file_digest(stream, "sha256").hexdigest()
    description.update(seed=args.seed, evaluation_clips=len(clips), fft=FFT_SIZE, hop=HOP,
                       window="periodic Hann", no_neural_training=True, classifier="nearest pooled STFT codeword")
    (args.out / "fit.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    rows = experiment(clips, centers, prototypes, args.seed, args.out)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out/"vq_rebuild.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=keys)
        out.writeheader()
        out.writerows(rows)
    counts = Counter((r["method"], r["context"]) for r in rows)
    print(f"{len(rows)} actual WAV observations, {len(clips)} test speakers; {dict(counts)}")


if __name__ == "__main__":
    main()
