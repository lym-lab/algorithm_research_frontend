"""Greedy layerwise contrastive-divergence pretraining on training data only."""
from __future__ import annotations

import time

from .models import require_torch


def pretrain_dbn(model, train_loader, epochs: int = 5, learning_rate: float = 0.001,
                 cd_steps: int = 1, device: str = "cpu") -> dict:
    torch, _ = require_torch()
    if epochs < 1 or cd_steps < 1:
        raise ValueError("DBN requires positive RBM epochs and CD steps")
    model.to(device)
    history = []
    start = time.perf_counter()
    with torch.no_grad():
        for layer_index, layer in enumerate(model.belief_layers):
            visible_bias = torch.zeros(layer.in_features, device=device)
            for epoch in range(1, epochs + 1):
                error_sum, count = 0.0, 0
                for features, _labels in train_loader:
                    raw = features.to(device)
                    if hasattr(model, "preprocess_input"):
                        visible = model.preprocess_input(raw)
                    else:
                        visible = raw.flatten(1)
                    for previous in model.belief_layers[:layer_index]:
                        visible = torch.sigmoid(previous(visible))
                    positive_hidden = torch.sigmoid(layer(visible))
                    negative_visible = visible
                    negative_hidden = positive_hidden
                    for _ in range(cd_steps):
                        hidden_sample = torch.bernoulli(negative_hidden)
                        reconstruction = hidden_sample @ layer.weight + visible_bias
                        if layer_index == 0:
                            negative_visible = reconstruction + torch.randn_like(reconstruction)
                        else:
                            reconstruction = torch.sigmoid(reconstruction)
                            negative_visible = torch.bernoulli(reconstruction)
                        negative_hidden = torch.sigmoid(layer(negative_visible))
                    batch_size = visible.shape[0]
                    weight_delta = (positive_hidden.T @ visible - negative_hidden.T @ negative_visible) / batch_size
                    layer.weight.add_(learning_rate * weight_delta)
                    layer.bias.add_(learning_rate * (positive_hidden - negative_hidden).mean(0))
                    visible_bias.add_(learning_rate * (visible - negative_visible).mean(0))
                    if not torch.isfinite(layer.weight).all():
                        raise FloatingPointError("non-finite RBM weights during pretraining")
                    error_sum += float((visible - reconstruction).square().mean()) * batch_size
                    count += batch_size
                if count == 0:
                    raise ValueError("DBN pretraining loader is empty")
                history.append({"layer": layer_index, "epoch": epoch,
                                "visible_distribution": "gaussian" if layer_index == 0 else "bernoulli",
                                "reconstruction_mse": error_sum / count})
    return {"algorithm": "greedy-cd-k", "cd_steps": cd_steps,
            "epochs_per_layer": epochs, "learning_rate": learning_rate,
            "elapsed_seconds": time.perf_counter() - start, "history": history}
