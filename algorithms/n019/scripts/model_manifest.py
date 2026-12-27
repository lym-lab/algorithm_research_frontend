"""校验时长模型、声码器和目标向量，生成模型清单。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from n019.duration import load_duration_checkpoint
from n019.manifest import sha256_file
from n019.vocoder import load_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--codebook", type=Path, help="训练时使用的 K=200 码本")
    args = parser.parse_args()
    root = args.folder.resolve()
    cpu = torch.device("cpu")
    hashes = {}
    if args.codebook:
        from n019.units import KMeansCodebook

        if KMeansCodebook.load(args.codebook).centroids.shape != (200, 768):
            raise ValueError("Expected a (200, 768) codebook")
        hashes["kmeans_k200.npz"] = sha256_file(args.codebook)
    keys = None
    for mode, dim in (("pred", 0), ("nt", 250), ("ecapa", 192)):
        duration = root / f"{mode}_duration.pt"
        _, ck = load_duration_checkpoint(duration, device=cpu)
        if ck["model_config"]["speaker_dim"] != dim:
            raise ValueError(f"Wrong conditioning width in {duration}")
        hashes[duration.name] = sha256_file(duration)
        if not dim:
            continue
        vocoder = root / f"{mode}_vocoder.pt"
        _, ck = load_generator(vocoder, cpu)
        if ck["config"]["speaker_dim"] != dim:
            raise ValueError(f"Wrong speaker width in {vocoder}")
        hashes[vocoder.name] = sha256_file(vocoder)
        bank = root / f"{mode}_target_bank.npz"
        with np.load(bank, allow_pickle=False) as archive:
            if len(archive.files) < 4 or (
                keys is not None and keys != set(archive.files)
            ):
                raise ValueError("Target IDs must match and allow four candidates")
            keys = set(archive.files)
            for name in keys:
                vector = archive[name]
                if vector.shape != (dim,) or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid vector for {name} in {bank}")
        hashes[bank.name] = sha256_file(bank)
    path = root / "manifest.json"
    path.write_text(
        json.dumps(hashes, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
