"""Build the pseudo-speaker pool described in the paper.

The manifest is a TSV/CSV-like text file with two columns:
``speaker_id<TAB>feature_npz_path``.  Each feature file must contain the
cached 256-D ``speaker`` embedding.  The output stores one mean embedding per
training speaker and can be sampled by downstream inference code.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from diffanon.data import load_npz


def main() -> None:
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path,
                        help="two-column TSV/CSV: speaker_id<TAB>feature_npz")
    source.add_argument("--audio-manifest", type=Path,
                        help="audio TSV: wav_path<TAB>speaker_id; pair with --features")
    p.add_argument("--features", type=Path,
                   help="feature cache directory, required with --audio-manifest")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.audio_manifest and args.features is None:
        p.error("--features is required with --audio-manifest")
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    manifest = args.manifest or args.audio_manifest
    assert manifest is not None
    for line_no, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", "\t").split("\t")
        if args.audio_manifest:
            if len(parts) < 2:
                raise ValueError(f"line {line_no}: expected wav_path<TAB>speaker_id")
            wav_path, speaker_id = parts[:2]
            matches = sorted(args.features.glob(f"*_{Path(wav_path).stem}.npz"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"line {line_no}: expected one feature for {wav_path}, found {len(matches)}"
                )
            path = matches[0]
        else:
            if len(parts) != 2:
                raise ValueError(f"line {line_no}: expected speaker_id<TAB>feature_npz")
            speaker_id, path = parts
        # The pool only needs speaker vectors; allow reduced-dimension smoke
        # feature caches while retaining strict validation for normal loading.
        groups[speaker_id].append(
            load_npz(path, embedding_dim=None, prosody_dim=None, speaker_dim=None).speaker.reshape(-1)
        )
    if not groups:
        raise ValueError("manifest contains no feature rows")
    ids = sorted(groups)
    pool = np.stack([np.mean(np.stack(groups[k]), axis=0) for k in ids]).astype(np.float32)
    # Normalize only after averaging, matching common speaker-embedding pool practice.
    pool /= np.linalg.norm(pool, axis=1, keepdims=True).clip(min=1e-8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, speaker_ids=np.asarray(ids), speakers=pool)
    print(f"saved {args.output}: {len(ids)} pseudo-speakers, dim={pool.shape[1]}")


if __name__ == "__main__":
    main()
