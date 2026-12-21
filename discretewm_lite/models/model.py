"""Complete lightweight DiscreteWM model."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..audio import SpectrogramTransform
from .networks import Localizer, Manipulator, MaskedDecoder, Restorer, VQEncoder
from .vq import VectorQuantizer


class DiscreteWMLite(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.config.validate()
        self.stft = SpectrogramTransform(self.config)
        self.encoder = VQEncoder(
            self.config.num_frequencies,
            self.config.hidden_dim,
            self.config.codebook_dim,
            self.config.num_res_blocks,
            self.config.dropout,
        )
        self.quantizer = VectorQuantizer(
            self.config.num_codes, self.config.codebook_dim
        )
        self.decoder = MaskedDecoder(
            self.config.num_frequencies,
            self.config.hidden_dim,
            self.config.codebook_dim,
            self.config.num_res_blocks,
            self.config.dropout,
        )
        self.localizer = Localizer(
            self.config.num_frequencies,
            self.config.hidden_dim,
            self.config.num_res_blocks,
            self.config.dropout,
        )
        self.restorer = Restorer(
            self.config.num_frequencies,
            self.config.hidden_dim,
            self.config.num_res_blocks,
            self.config.dropout,
        )
        self.manipulator = Manipulator(
            self.config.num_codes,
            self.config.hidden_dim,
            self.config.transformer_layers,
            self.config.transformer_heads,
            self.config.transformer_ff_dim,
            self.config.dropout,
        )

    def encode(self, log_magnitude: Tensor) -> dict[str, Tensor]:
        features = self.encoder(log_magnitude)
        return self.quantizer(features)

    def decode_tokens(
        self,
        token_ids: Tensor,
        log_magnitude: Tensor,
        mask: Tensor,
        token_vectors: Tensor | None = None,
    ) -> Tensor:
        """Reconstruct only masked frames and preserve all other input frames.

        Training supplies straight-through quantized vectors so reconstruction
        gradients reach the encoder; inference uses discrete token embeddings.
        """
        if mask.shape != token_ids.shape or mask.dtype != torch.bool:
            raise ValueError("mask must match token IDs and be boolean")
        masked_input = log_magnitude.masked_fill(mask.unsqueeze(-1), 0.0)
        if token_vectors is None:
            token_vectors = self.quantizer.embedding(token_ids)
        elif token_vectors.shape != (*token_ids.shape, self.config.codebook_dim):
            raise ValueError("token_vectors has an incompatible shape")
        prediction = self.decoder(token_vectors, masked_input)
        return torch.where(mask.unsqueeze(-1), prediction, log_magnitude)

    def forward(self, waveform: Tensor, mask: Tensor) -> dict[str, Tensor]:
        log_magnitude, phase = self.stft(waveform)
        encoded = self.encode(log_magnitude)
        reconstructed = self.decode_tokens(
            encoded["indices"], log_magnitude, mask, encoded["quantized"]
        )
        restored_waveform = self.stft.inverse(reconstructed, phase, waveform.shape[-1])
        restored_magnitude, _ = self.stft(restored_waveform)
        return {
            **encoded,
            "log_magnitude": log_magnitude,
            "reconstructed": reconstructed,
            "waveform": restored_waveform,
            "restored_magnitude": restored_magnitude,
            "localizer_logits": self.localizer(restored_magnitude),
            "restorer_logits": self.restorer(restored_magnitude),
        }
