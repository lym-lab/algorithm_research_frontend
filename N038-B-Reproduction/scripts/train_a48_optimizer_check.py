"""Synthetic integration check for the A48 architecture with SGD and Adam.

This verifies the adapter, gradients, loss, fresh initialization and checkpoint
restoration. It deliberately does not train on unknown A train/test sources.
It is not a reproduction accuracy experiment or a paired result versus A.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.a48 import A48Adapter
from n038b.a48_torch import A48Torch
from n038b.training import TrainingConfig, train_model, evaluate_checkpoint


def examples(adapter, identifiers):
    blocks, targets = [], []
    for identity in identifiers:
        rng = np.random.default_rng(identity)
        t = np.arange(64000) / 16000
        audio = (.22 * np.sin(2 * np.pi * (390 + identity % 71) * t)
                 + .1 * np.cos(2 * np.pi * 719 * t) + rng.normal(0, .02, len(t)))
        payload = rng.integers(0, 2, 1024, dtype="u1")
        marked, public = adapter.embed(audio, payload)
        blocks.append(adapter.make_blocks(marked, public))
        targets.append(payload.reshape(32, 32).astype("f"))
    return torch.utils.data.TensorDataset(torch.from_numpy(np.concatenate(blocks)),
                                          torch.from_numpy(np.concatenate(targets)))


def main():
    torch.set_num_threads(2)
    adapter = A48Adapter(121)
    data = {"train": examples(adapter, [483801, 483802]), "validation": examples(adapter, [483901])}
    destination = Path(__file__).resolve().parents[1] / "results/a48_optimizer_integration"
    reports = {}
    for optimizer in ("sgd", "adam"):
        output = destination / optimizer
        if output.exists():
            raise FileExistsError(f"Use a new directory for new runs: {output}")
        loaders = {split: torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=split == "train",
                   generator=torch.Generator().manual_seed(121)) for split, dataset in data.items()}
        config = TrainingConfig(model="a48", optimizer=optimizer, activation="sgelu", loss="mse",
                                seed=121, epochs=10, min_epochs=10, batch_size=32,
                                data_role="synthetic_optimizer_integration_not_paper_result")
        training = train_model(loaders["train"], loaders["validation"], config, output)
        evaluation = evaluate_checkpoint(training["checkpoint"], loaders["validation"])
        state = torch.load(training["checkpoint"], weights_only=True)
        port = A48Torch(adapter.network.init(121))
        port.load_state_dict(state["model_state"])
        exported = port.export_arrays()
        x = data["validation"].tensors[0][:2]
        with torch.no_grad():
            port_probability = torch.sigmoid(port(x)).numpy()
        native_probability = adapter.api.predict(x.numpy(), exported)
        max_delta = float(np.max(np.abs(port_probability - native_probability)))
        np.testing.assert_allclose(port_probability, native_probability, rtol=2e-5, atol=2e-6)
        reports[optimizer] = {"training": training, "validation": evaluation,
                              "exported_native_probability_max_difference": max_delta,
                              "initialization": "A network.init(121), fresh; frozen trained weights not used"}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for optimizer, result in reports.items():
        print(optimizer, "BER", result["validation"]["metrics"]["ber"],
              "native_max_delta", result["exported_native_probability_max_difference"])


if __name__ == "__main__":
    main()
