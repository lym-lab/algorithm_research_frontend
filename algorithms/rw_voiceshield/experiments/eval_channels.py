"""Evaluate RW-VoiceShield robustness under real-world audio channels & codecs,
and measure perturbation Power Spectral Density (PSD) band energy."""

import argparse
import csv
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import fmean

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "repro"
DEMO_DIR = ROOT / "demo_eval"
sys.path[:0] = [
    str(REPRO),
    str(ROOT),
    str(REPRO / "train_deps"),
    str(DEMO_DIR / ".deps"),
    str(DEMO_DIR / ".pesq" / "Lib" / "site-packages"),
]

from demo_eval import evaluate as metrics
from freevc.convert_local import FreeVCConverter
from train_whitebox import FreeVCConditioning, RATE, build_model, load_audio, protect_audio

CHANNELS = ("clean", "mp3", "opus", "resample_8k", "lowpass_3k4", "awgn_20db")
BANDS = (
    ("0_1k", 0.0, 1000.0),
    ("1k_2k", 1000.0, 2000.0),
    ("2k_3k4", 2000.0, 3400.0),
    ("3k4_8k", 3400.0, 8000.0),
)


def apply_channel(waveform: np.ndarray, channel: str, seed: int) -> np.ndarray:
    x = np.asarray(waveform, dtype=np.float32)
    n = len(x)
    if channel == "clean":
        y = x.copy()
    elif channel == "mp3":
        buf = io.BytesIO()
        sf.write(buf, x, RATE, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.9)
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32")
    elif channel == "opus":
        buf = io.BytesIO()
        sf.write(buf, x, RATE, format="OGG", subtype="OPUS", compression_level=0.9)
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32")
    elif channel == "resample_8k":
        down = resample_poly(x, 1, 2)
        y = resample_poly(down, 2, 1).astype(np.float32)
    elif channel == "lowpass_3k4":
        sos = butter(4, 3400.0 / (RATE / 2.0), btype="low", output="sos")
        y = sosfiltfilt(sos, x).astype(np.float32)
    elif channel == "awgn_20db":
        rng = np.random.default_rng(seed)
        sig_pow = float(np.mean(x.astype(np.float64) ** 2))
        noise = rng.standard_normal(n).astype(np.float32)
        noise_pow = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
        scale = np.sqrt(sig_pow / noise_pow) * (10.0 ** (-20.0 / 20.0))
        y = (x + scale * noise).astype(np.float32)
    else:
        raise ValueError(f"Unknown channel: {channel}")

    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def select_balanced_trials(manifest: Path, wav_root: Path, per_speaker: int):
    by_spk = defaultdict(list)
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, o, a = line.split()
        paths = []
        for entry in (c, o, a):
            p = Path(entry)
            if not p.is_absolute() or not p.is_file():
                p = wav_root.joinpath(*PurePosixPath(entry).parts[-2:])
            paths.append(p)
        spk = paths[1].parent.name
        if len(by_spk[spk]) < per_speaker:
            by_spk[spk].append(tuple(paths))
    selected = []
    for spk in sorted(by_spk):
        selected.extend(by_spk[spk])
    return selected


def compute_psd_bands(delta: np.ndarray):
    nperseg = min(1024, len(delta))
    freqs, psd = welch(delta.astype(np.float64), fs=RATE, nperseg=nperseg)
    total = float(np.trapezoid(psd, freqs)) + 1e-18
    ratios = {}
    for name, f_lo, f_hi in BANDS:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        ratios[name] = float(np.trapezoid(psd[mask], freqs[mask]) / total)
    return freqs, psd, ratios


@torch.inference_mode()
def embed_ecapa(encoder, signal: np.ndarray, device: str) -> torch.Tensor:
    return encoder.encode_batch(torch.from_numpy(signal).unsqueeze(0).to(device)).flatten()


def run(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(args.threads)
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    trials = select_balanced_trials(args.manifest, args.wav_root, args.per_speaker)
    print(f"[{args.label}] Selected {len(trials)} balanced trials on {device}", flush=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model().to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    snr_db = float(args.snr_db if args.snr_db is not None else ckpt.get("snr_db", 20.0))

    conditioning = FreeVCConditioning(args.speaker_weights, device, wav_cache_size=0)
    encoder = metrics.load_encoder(DEMO_DIR / "cache" / "ecapa_source", device)
    converter = FreeVCConverter(
        content_device=device,
        content_dtype=torch.float32,
        cuda_decoder=(device == "cuda"),
        decoder_dtype=torch.float32,
        speaker_device=device,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_channel = {ch: [] for ch in CHANNELS}
    psd_accum = None
    psd_freqs = None
    band_accum = {name: [] for name, _, _ in BANDS}
    survival_accum = {ch: [] for ch in CHANNELS}

    for idx, (content_path, ref_path, alt_path) in enumerate(trials, 1):
        clean, protected = protect_audio(
            model, conditioning, load_audio(ref_path), load_audio(alt_path), snr_db
        )
        # PCM16 quantization to match standard evaluation
        clean = np.round(np.clip(clean, -1.0, 1.0) * 32767.0).astype(np.float32) / 32768.0
        protected = np.round(np.clip(protected, -1.0, 1.0) * 32767.0).astype(np.float32) / 32768.0

        delta = protected - clean
        delta_energy = float(np.mean(delta.astype(np.float64) ** 2)) + 1e-12
        freqs, psd, band_ratios = compute_psd_bands(delta)
        if len(freqs) == 513:
            psd_freqs = freqs
            psd_accum = psd if psd_accum is None else (psd_accum + psd)
        for bname, val in band_ratios.items():
            band_accum[bname].append(val)

        features = converter.encode_content(load_audio(content_path))
        torch.manual_seed(args.seed + idx)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed + idx)
        before = converter.convert_features(features, clean)
        before = np.round(np.clip(before, -1.0, 1.0) * 32767.0).astype(np.float32) / 32768.0

        emb_ori = embed_ecapa(encoder, clean, device)
        emb_before = embed_ecapa(encoder, before, device)
        sim_before = float(F.cosine_similarity(emb_ori, emb_before, dim=0))
        eligible = sim_before >= metrics.ASV_THRESHOLD

        clean_metrics = metrics.input_metrics(clean, protected)

        for ch in CHANNELS:
            deg_prot = apply_channel(protected, ch, args.seed + idx * 17)
            deg_clean = apply_channel(clean, ch, args.seed + idx * 17)
            # Perturbation survival energy after the channel
            residual = deg_prot - deg_clean
            res_energy = float(np.mean(residual.astype(np.float64) ** 2))
            survival_accum[ch].append(res_energy / delta_energy)

            torch.manual_seed(args.seed + idx)
            if device == "cuda":
                torch.cuda.manual_seed_all(args.seed + idx)
            after = converter.convert_features(features, deg_prot)
            after = np.round(np.clip(after, -1.0, 1.0) * 32767.0).astype(np.float32) / 32768.0

            emb_prot = embed_ecapa(encoder, deg_prot, device)
            emb_after = embed_ecapa(encoder, after, device)
            sim_prot = float(F.cosine_similarity(emb_ori, emb_prot, dim=0))
            sim_after = float(F.cosine_similarity(emb_ori, emb_after, dim=0))

            after_below = sim_after < metrics.ASV_THRESHOLD
            rows_by_channel[ch].append({
                "case": idx,
                "speaker": ref_path.parent.name,
                "protected_reference": ref_path.name,
                "channel": ch,
                "similarity_before": sim_before,
                "similarity_protected": sim_prot,
                "similarity_after": sim_after,
                "eligible": eligible,
                "attack_success": eligible and after_below,
                "speaker_preserved": sim_prot >= metrics.ASV_THRESHOLD,
                "clean_author_snr_db": clean_metrics["author_snr_db"],
                "clean_pesq_wb": clean_metrics["pesq_wb"],
                "clean_estoi": clean_metrics["estoi"],
                "perturbation_survival_ratio": res_energy / delta_energy,
            })

        if idx == 1 or idx % 30 == 0 or idx == len(trials):
            print(f"[{args.label}] {idx}/{len(trials)} trials ({time.perf_counter() - started:.1f}s)", flush=True)

    channel_summaries = {}
    all_rows = []
    for ch in CHANNELS:
        rows = rows_by_channel[ch]
        all_rows.extend(rows)
        elig = [r for r in rows if r["eligible"]]
        attacks = sum(r["attack_success"] for r in elig)
        preserved = sum(r["speaker_preserved"] for r in rows)
        channel_summaries[ch] = {
            "n": len(rows),
            "n_eligible": len(elig),
            "n_attacks_among_eligible": attacks,
            "conditional_asr": attacks / len(elig) if elig else 0.0,
            "n_preserved": preserved,
            "psr": preserved / len(rows),
            "mean_sim_before": fmean(r["similarity_before"] for r in rows),
            "mean_sim_protected": fmean(r["similarity_protected"] for r in rows),
            "mean_sim_after": fmean(r["similarity_after"] for r in rows),
            "mean_perturbation_survival_ratio": fmean(survival_accum[ch]),
        }

    with (args.output_dir / "per_channel_sample.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    if psd_freqs is not None and psd_accum is not None:
        np.savez(args.output_dir / "perturbation_psd.npz", freqs=psd_freqs, psd=psd_accum / len(trials))

    summary = {
        "label": args.label,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": ckpt.get("step"),
        "snr_db": snr_db,
        "trials": len(trials),
        "per_speaker": args.per_speaker,
        "clean_quality": {
            "author_snr_db": fmean(r["clean_author_snr_db"] for r in rows_by_channel["clean"]),
            "pesq_wb": fmean(r["clean_pesq_wb"] for r in rows_by_channel["clean"]),
            "estoi": fmean(r["clean_estoi"] for r in rows_by_channel["clean"]),
        },
        "perturbation_band_energy_ratio": {k: fmean(v) for k, v in band_accum.items()},
        "channels": channel_summaries,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if device == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speaker-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, default=REPRO / "data" / "wav16_soxr_trim20")
    parser.add_argument("--manifest", type=Path, default=REPRO / "data" / "full_soxr_trim20" / "test_pairs.txt")
    parser.add_argument("--per-speaker", type=int, default=10)
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cuda", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
