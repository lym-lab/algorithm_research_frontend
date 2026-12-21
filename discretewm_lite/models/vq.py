"""Vector quantizer with straight-through gradients and usage diagnostics."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class VectorQuantizer(nn.Module):
    """VQ with optional CVQ online updates for under-optimized code vectors.

    CVQ implements equations 4--6 of Zheng and Vedaldi (2023), using the
    closest encoded feature as each entry's anchor. It is training-only and
    does not add the contrastive loss that DiscreteWM explicitly excludes.
    """

    def __init__(self, num_codes: int = 128, codebook_dim: int = 32):
        super().__init__()
        self.num_codes = num_codes
        self.codebook_dim = codebook_dim
        self.embedding = nn.Embedding(num_codes, codebook_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_codes, 1.0 / num_codes)
        # Running usage is transient training state, not an inference parameter.
        # Non-persistent buffers keep all existing checkpoints strictly loadable.
        self.register_buffer("average_usage", torch.zeros(num_codes), persistent=False)
        self.cvq_enabled = False
        self.cvq_decay = 0.99
        self.cvq_anchor = "closest"
        self.cvq_epsilon = 1e-3

    def configure_cvq(
        self,
        enabled: bool = True,
        decay: float = 0.99,
        anchor: str = "closest",
        epsilon: float = 1e-3,
    ) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("cvq_enabled must be boolean")
        if not 0.0 < decay < 1.0:
            raise ValueError("cvq_decay must be between 0 and 1")
        if anchor != "closest":
            raise ValueError("Only the deterministic 'closest' CVQ anchor is supported")
        if epsilon <= 0.0:
            raise ValueError("cvq_epsilon must be positive")
        self.cvq_enabled = enabled
        self.cvq_decay = float(decay)
        self.cvq_anchor = anchor
        self.cvq_epsilon = float(epsilon)
        self.average_usage.zero_()

    def _distances(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.codebook_dim:
            raise ValueError("Incorrect codebook feature dimension")
        flat = inputs.reshape(-1, self.codebook_dim)
        if flat.shape[0] == 0:
            raise ValueError("Cannot quantize an empty feature tensor")
        return (
            flat.square().sum(dim=1, keepdim=True)
            - 2.0 * flat @ self.embedding.weight.t()
            + self.embedding.weight.square().sum(dim=1).unsqueeze(0)
        )

    def nearest(self, inputs: Tensor) -> Tensor:
        return self._distances(inputs).argmin(dim=1).reshape(*inputs.shape[:-1])

    @torch.no_grad()
    def _update_cvq(self, inputs: Tensor, one_hot: Tensor) -> None:
        """Move less-used entries toward feature anchors using running usage."""
        flat = inputs.detach().reshape(-1, self.codebook_dim)
        probabilities = one_hot.mean(dim=0)
        self.average_usage.mul_(self.cvq_decay).add_(
            probabilities, alpha=1.0 - self.cvq_decay
        )
        distances = self._distances(flat)
        anchors = flat[distances.argmin(dim=0)]
        update_weight = torch.exp(
            -(self.average_usage * self.num_codes * 10.0)
            / (1.0 - self.cvq_decay)
            - self.cvq_epsilon
        ).unsqueeze(1)
        self.embedding.weight.mul_(1.0 - update_weight).add_(
            anchors * update_weight
        )

    def forward(self, inputs: Tensor) -> dict[str, Tensor]:
        indices = self.nearest(inputs)
        quantized = self.embedding(indices)
        codebook_loss = F.mse_loss(quantized, inputs.detach())
        commitment_loss = F.mse_loss(inputs, quantized.detach())
        straight_through = inputs + (quantized - inputs).detach()
        flat_indices = indices.reshape(-1)
        one_hot = F.one_hot(flat_indices, self.num_codes).float()
        probabilities = one_hot.mean(dim=0)
        perplexity = torch.exp(-(probabilities * (probabilities + 1e-10).log()).sum())
        usage = (one_hot.sum(dim=0) > 0).float().mean()
        if self.training and self.cvq_enabled:
            self._update_cvq(inputs, one_hot)
        return {
            "quantized": straight_through,
            "indices": indices,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
            "perplexity": perplexity,
            "usage": usage,
        }

    def nearest_with_parity(self, token_ids: Tensor, parity: int) -> Tensor:
        """Documented stage-1 fallback: nearest code vector with requested parity."""
        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        candidates = torch.arange(
            parity, self.num_codes, 2, device=token_ids.device
        )
        vectors = self.embedding(token_ids)
        candidate_vectors = self.embedding(candidates)
        distances = (vectors.unsqueeze(-2) - candidate_vectors).square().sum(dim=-1)
        chosen = distances.argmin(dim=-1)
        return candidates[chosen]
