from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from nvae.metrics import pair_cosine_similarity
from nvae.model import HierarchicalSpeakerNVAE, NVAEConfig


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT / "data" / "campplus_embeddings.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "nvae_small.pt",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(4)
    payload = np.load(args.embeddings, allow_pickle=True)
    embeddings = torch.from_numpy(payload["embeddings"]).float()
    permutation = torch.randperm(embeddings.shape[0])
    validation_size = max(32, int(embeddings.shape[0] * 0.1))
    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]
    training_embeddings = embeddings[training_indices]
    validation_embeddings = embeddings[validation_indices]

    model = HierarchicalSpeakerNVAE(NVAEConfig())
    model.normalizer.fit(training_embeddings)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )
    loader = DataLoader(
        TensorDataset(training_embeddings),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_validation = math.inf
    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "validation_loss": [],
        "reconstruction": [],
        "kl": [],
        "freebits": [],
        "spectral": [],
    }
    best_checkpoint = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        beta = min(1.0, epoch / max(args.warmup_epochs, 1))
        running_loss = 0.0
        last_diagnostics = None
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            diagnostics = model.forward_diagnostics(batch)
            loss = (
                diagnostics["reconstruction"]
                + beta * diagnostics["kl"]
                + model.config.spectral_coefficient * diagnostics["spectral"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.item()) * batch.shape[0]
            last_diagnostics = diagnostics

        scheduler.step()
        model.eval()
        with torch.no_grad():
            validation_diagnostics = model.forward_diagnostics(
                validation_embeddings
            )
            validation_loss = float(validation_diagnostics["loss"].item())

        train_loss = running_loss / training_embeddings.shape[0]
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["reconstruction"].append(
            float(last_diagnostics["reconstruction"].item())
        )
        history["kl"].append(float(last_diagnostics["kl"].item()))
        history["freebits"].append(float(last_diagnostics["freebits"].item()))
        history["spectral"].append(
            float(last_diagnostics["spectral"].item())
        )

        if validation_loss < best_validation:
            best_validation = validation_loss
            best_checkpoint = model.checkpoint(history)

        if epoch == 1 or epoch % 40 == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:03d} "
                f"train={train_loss:.4f} "
                f"val={validation_loss:.4f} "
                f"recon={history['reconstruction'][-1]:.4f} "
                f"kl={history['kl'][-1]:.4f}",
                flush=True,
            )

    if best_checkpoint is None:
        best_checkpoint = model.checkpoint(history)
    best_checkpoint["validation_size"] = validation_size
    best_checkpoint["training_size"] = int(training_embeddings.shape[0])
    best_checkpoint["seed"] = args.seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_checkpoint, args.output)

    model.eval()
    with torch.no_grad():
        reconstructed = model.reconstruct(validation_embeddings)
    cosine = pair_cosine_similarity(
        validation_embeddings.numpy(),
        reconstructed.numpy(),
    )
    metrics = {
        "best_validation_loss": best_validation,
        "validation_reconstruction_cosine_mean": float(np.mean(cosine)),
        "validation_reconstruction_cosine_std": float(np.std(cosine)),
        "training_size": int(training_embeddings.shape[0]),
        "validation_size": validation_size,
    }
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
