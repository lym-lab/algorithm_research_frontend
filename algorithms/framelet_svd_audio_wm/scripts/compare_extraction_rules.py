"""Compare fixed and paper extraction rules on the same saved watermarked audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_experiment import _compact_voiced_frames, make_payload
from src.framelet_svd_audio_wm.attacks import paper_attack_set
from src.framelet_svd_audio_wm.extract import extract_watermark


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--signal-type", choices=("music", "speech"), required=True)
    parser.add_argument("--payload", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--attack-seed", type=int, default=314159)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--include-g711", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.epsilon):
        parser.error("--epsilon must be finite.")
    if args.include_g711 and args.signal_type != "speech":
        parser.error("--include-g711 requires speech.")
    source = args.source_results.resolve()
    output = args.output_dir.resolve()
    if output == source:
        parser.error("--output-dir must differ from --source-results.")
    files = sorted((source / "audio").glob(f"*_{args.signal_type}_*_watermarked.wav"))
    if not files:
        parser.error(f"No saved watermarked audio found in {source / 'audio'}.")
    payload = make_payload(args.payload, args.seed)
    rows: list[dict[str, object]] = []
    inputs: list[dict[str, object]] = []
    for wav_path in files:
        stem = wav_path.stem.removesuffix("_watermarked")
        metadata_path = source / "logs" / f"{stem}_metadata.npz"
        table_path = source / "tables" / f"{stem}.csv"
        selection_path = source / "logs" / f"{stem}_voiced_frames.npz"
        sample_rate, raw_audio = wavfile.read(wav_path)
        audio = np.asarray(raw_audio, dtype=np.float64)
        if audio.ndim != 1 or not np.all(np.isfinite(audio)):
            raise ValueError(f"Expected finite mono audio: {wav_path}")
        table = pd.read_csv(table_path)
        if table.empty or int(table["Payload bits"].iloc[0]) != args.payload:
            raise ValueError(f"Payload mismatch or empty table: {table_path}")
        attacks = paper_attack_set(
            sample_rate,
            args.signal_type,
            seed=args.attack_seed,
            include_mp3=args.signal_type == "music",
            include_g711=args.include_g711,
        )
        attacks = {"no_attack": lambda signal: signal, **attacks}
        selection = None
        if args.signal_type == "speech":
            with np.load(selection_path, allow_pickle=False) as archive:
                selection = (archive["voiced_mask"].copy(), int(archive["frame_size"]))
        for name, attack in attacks.items():
            attacked = attack(audio.copy())
            if selection is not None:
                attacked = _compact_voiced_frames(attacked, selection[0], selection[1])
            for mode in ("fixed", "paper"):
                recovered = extract_watermark(
                    attacked,
                    metadata_path=metadata_path,
                    epsilon=args.epsilon if mode == "fixed" else None,
                    extraction_mode=mode,
                )
                errors = int(np.count_nonzero(recovered != payload))
                rows.append({
                    "file": stem.split(f"_{args.signal_type}_")[0],
                    "attack": name,
                    "extraction_mode": mode,
                    "bit_errors": errors,
                    "bits": int(payload.size),
                    "ber_percent": 100.0 * errors / payload.size,
                    "alpha": float(table["Alpha"].iloc[0]),
                })
        input_entry: dict[str, object] = {
            "audio": str(wav_path),
            "audio_sha256": _sha256(wav_path),
            "metadata_sha256": _sha256(metadata_path),
            "table_sha256": _sha256(table_path),
        }
        if selection is not None:
            input_entry["voiced_selection_sha256"] = _sha256(selection_path)
        inputs.append(input_entry)
        print(f"Completed {stem}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / "per_file_attacks.csv", index=False, encoding="utf-8-sig")
    summary = result.groupby(["attack", "extraction_mode"], as_index=False)[["bit_errors", "bits"]].sum()
    summary["ber_percent"] = 100.0 * summary["bit_errors"] / summary["bits"]
    summary.to_csv(output / "attack_summary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "signal_type": args.signal_type,
        "source_results": str(source),
        "payload_bits": args.payload,
        "payload_seed": args.seed,
        "attack_seed": args.attack_seed,
        "fixed_epsilon": args.epsilon,
        "paper_rule": "per-frame non-diagonal mean, per-bit majority; ties are one",
        "partial_repetitions": "each bit uses all available observations",
        "same_attacked_audio_for_both_rules": True,
        "alpha_optimization": "not rerun by this comparison",
        "files": inputs,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in (
                Path(__file__).resolve(),
                PROJECT_ROOT / "src" / "framelet_svd_audio_wm" / "extract.py",
                PROJECT_ROOT / "src" / "framelet_svd_audio_wm" / "attacks.py",
            )
        },
    }
    (output / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
