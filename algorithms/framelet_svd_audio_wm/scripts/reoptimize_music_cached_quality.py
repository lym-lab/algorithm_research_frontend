"""Recompute paper-rule BER search using a verified previous music ODG cache."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_experiment import load_audio, make_payload
from scripts.optimize_alpha import optimize_alpha
from src.framelet_svd_audio_wm.attacks import paper_attack_set
from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import evaluate_robustness, snr_db

SOURCE = ROOT / "results" / "usac_peaq_basic_adaptive_constrained_20261217"
OUTPUT = ROOT / "results" / "paper_rule_music_reoptimized_20261217"
DATA = ROOT / "data" / "raw" / "Audio-Samples-AMR-WB"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest_path = SOURCE / "experiment_manifest.json"
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sys.version.split()[0] != prior["runtime"]["python"]:
        raise RuntimeError("Python version differs from the original ODG experiment.")
    if np.__version__ != prior["runtime"]["numpy"] or scipy.__version__ != prior["runtime"]["scipy"]:
        raise RuntimeError("NumPy or SciPy version differs from the original ODG experiment.")
    for path in (
        "src/framelet_svd_audio_wm/framelet.py",
        "src/framelet_svd_audio_wm/attacks.py",
        "experiments/peaq_octave_adapter.py",
    ):
        if digest(ROOT / path) != prior["source_sha256"][path]:
            raise RuntimeError(f"Original source differs: {path}")
    embed_source = (ROOT / "src" / "framelet_svd_audio_wm" / "embed.py").read_bytes()
    old_doc = (
        b"Extraction applies Eq. (17) with an explicit epsilon supplied to\r\n"
        b"    :func:`extract.extract_watermark`. The built-in implementation uses the"
    )
    new_doc = (
        b"Extraction supports a fixed threshold or the paper's per-frame threshold\r\n"
        b"    and majority vote. The built-in implementation uses the"
    )
    if embed_source.count(new_doc) != 1 or hashlib.sha256(embed_source.replace(new_doc, old_doc)).hexdigest() != prior["source_sha256"]["src/framelet_svd_audio_wm/embed.py"]:
        raise RuntimeError("Embedding source differs beyond the documented docstring change.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    bits = make_payload(900, 2026)
    summaries = []
    all_attacks = []
    for entry in prior["files"]:
        source = DATA / entry["file"]
        if digest(source) != entry["input_sha256"]:
            raise RuntimeError(f"Input hash differs from original ODG experiment: {source}")
        audio, sample_rate = load_audio(source)
        if sample_rate != 48000:
            raise ValueError(f"Unexpected sample rate: {source}")
        old_path = ROOT / entry["watermarked_file"]
        if digest(old_path) != entry["watermarked_sha256"]:
            raise RuntimeError(f"Historical watermarked file hash differs: {old_path}")
        with tempfile.TemporaryDirectory(prefix="paper-music-verify-") as directory:
            marked = embed_audio(audio, bits, alpha=entry["alpha_opt"], metadata_path=Path(directory) / "old.npz", frame_length=512)
            saved_rate, saved = wavfile.read(old_path)
            if saved_rate != sample_rate or not np.array_equal(marked.astype(np.float32), saved):
                raise RuntimeError(f"Recreated watermarked audio differs from original: {source}")

        candidates = [item for item in entry["alpha_search"]["candidates"] if item["quality_eligible"]]
        if not candidates or any(not -1.0 <= item["quality_score"] <= 0.0 for item in candidates):
            raise ValueError(f"Invalid cached quality candidates for {source}")
        optimization_attacks = paper_attack_set(sample_rate, "music", seed=2026)
        candidate_results = []
        for item in candidates:
            alpha = item["alpha"]
            result = optimize_alpha(
                audio, bits, alpha1=alpha, alpha2=alpha, delta=0.01,
                attacks=optimization_attacks, epsilon=None, extraction_mode="paper",
                frame_length=512,
            )
            candidate_results.append({
                "alpha": alpha,
                "cached_odg": item["quality_score"],
                "mean_ber": result.minimum_mean_ber,
                "ber_by_attack": result.candidates[0].ber_by_attack,
            })
        best = min(candidate_results, key=lambda item: item["mean_ber"])
        name = source.stem
        metadata = OUTPUT / f"{name}_metadata.npz"
        marked = embed_audio(audio, bits, alpha=best["alpha"], metadata_path=metadata, frame_length=512)
        wavfile.write(OUTPUT / f"{name}_watermarked.wav", sample_rate, marked.astype(np.float32))
        attacks = paper_attack_set(sample_rate, "music", seed=314159)
        robustness = evaluate_robustness(
            marked, bits, attacks, metadata_path=metadata, epsilon=None,
            extractor=partial(extract_watermark, extraction_mode="paper"),
        )
        robustness.insert(0, "file", name)
        all_attacks.append(robustness)
        no_attack = extract_watermark(marked, metadata_path=metadata, extraction_mode="paper")
        summaries.append({
            "file": name,
            "alpha": best["alpha"],
            "cached_odg": best["cached_odg"],
            "snr_db": snr_db(audio, marked),
            "no_attack_bit_errors": int(np.count_nonzero(no_attack != bits)),
            "bits": len(bits),
            "candidates": candidate_results,
        })
        print(f"Completed {name}: alpha={best['alpha']:.9g}, cached ODG={best['cached_odg']:.6g}", flush=True)

    table = pd.concat(all_attacks, ignore_index=True)
    table.to_csv(OUTPUT / "per_file_attacks.csv", index=False, encoding="utf-8-sig")
    summary = table.groupby("Attack", as_index=False)[["Bit errors", "Bits"]].sum()
    summary["BER (%)"] = summary["Bit errors"] * 100.0 / summary["Bits"]
    summary.to_csv(OUTPUT / "attack_summary.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "experiment_manifest.json").write_text(json.dumps({
        "description": "Reoptimized paper-rule BER on original ODG-eligible candidate grid; ODG values were reused, not remeasured.",
        "prior_manifest_sha256": digest(manifest_path),
        "optimization_seed": 2026,
        "evaluation_seed": 314159,
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (
            Path(__file__).resolve(), ROOT / "scripts" / "optimize_alpha.py",
            ROOT / "src" / "framelet_svd_audio_wm" / "extract.py",
        )},
        "files": summaries,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
