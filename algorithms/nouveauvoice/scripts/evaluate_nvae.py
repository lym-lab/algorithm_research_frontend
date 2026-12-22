from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from nvae.metrics import (
    pair_cosine_similarity,
    rbf_mmd,
    top_k_mean_similarity,
)
from nvae.model import HierarchicalSpeakerNVAE


SAMPLING_TEMPERATURE = 2.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT / "data" / "campplus_embeddings.npz",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "nvae_small.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "nvae_metrics.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gmm-components", type=int, default=16)
    args = parser.parse_args()

    payload = np.load(args.embeddings, allow_pickle=True)
    embeddings = payload["embeddings"].astype(np.float32)
    tensor = torch.from_numpy(embeddings)
    model = HierarchicalSpeakerNVAE.from_checkpoint(str(args.checkpoint))
    generator = torch.Generator().manual_seed(args.seed)

    curve = []
    for strength in range(model.config.latent_groups + 1):
        anonymized = model.anonymize(
            tensor,
            strength=strength,
            generator=generator,
            temperature=SAMPLING_TEMPERATURE,
        ).numpy()
        cosine = pair_cosine_similarity(embeddings, anonymized)
        curve.append(
            {
                "strength": strength,
                "cosine_to_original": float(np.mean(cosine)),
                "cosine_std": float(np.std(cosine)),
                "top5_similarity": top_k_mean_similarity(anonymized),
                "mmd_to_original": rbf_mmd(embeddings, anonymized),
            }
        )

    sampled, _ = model.sample_prior(
        embeddings.shape[0],
        temperature=SAMPLING_TEMPERATURE,
    )
    sampled = sampled.detach().numpy()
    result = {
        "num_embeddings": int(embeddings.shape[0]),
        "sampling_temperature": SAMPLING_TEMPERATURE,
        "curve": curve,
        "prior_sample": {
            "top5_similarity": top_k_mean_similarity(sampled),
            "mmd_to_original": rbf_mmd(embeddings, sampled),
        },
        "real": {
            "top5_similarity": top_k_mean_similarity(embeddings),
        },
        "gmm_baseline": None,
    }

    try:
        from sklearn.mixture import GaussianMixture

        gmm = GaussianMixture(
            n_components=args.gmm_components,
            covariance_type="diag",
            random_state=args.seed,
            max_iter=300,
        )
        gmm.fit(embeddings)
        gmm_samples = gmm.sample(embeddings.shape[0])[0].astype(np.float32)
        result["gmm_baseline"] = {
            "components": args.gmm_components,
            "top5_similarity": top_k_mean_similarity(gmm_samples),
            "mmd_to_original": rbf_mmd(embeddings, gmm_samples),
        }
    except ImportError:
        result["gmm_baseline_error"] = "scikit-learn is not installed"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
