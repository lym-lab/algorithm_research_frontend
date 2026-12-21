"""Reconstruction and multi-resolution STFT losses."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes: tuple[int, ...] = (256, 128, 64)):
        super().__init__()
        self.fft_sizes = fft_sizes
        for index, size in enumerate(fft_sizes):
            self.register_buffer(f"window_{index}", torch.hann_window(size), persistent=False)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have identical shapes")
        total = prediction.new_zeros(())
        for index, size in enumerate(self.fft_sizes):
            window = getattr(self, f"window_{index}")
            kwargs = {
                "n_fft": size,
                "hop_length": size // 4,
                "win_length": size,
                "window": window,
                "center": True,
                "return_complex": True,
            }
            predicted_magnitude = torch.stft(prediction, **kwargs).abs()
            target_magnitude = torch.stft(target, **kwargs).abs()
            convergence = torch.linalg.vector_norm(target_magnitude - predicted_magnitude) / (
                torch.linalg.vector_norm(target_magnitude) + 1e-7
            )
            magnitude_loss = F.l1_loss(
                torch.log1p(predicted_magnitude), torch.log1p(target_magnitude)
            )
            total = total + convergence + magnitude_loss
        return total / len(self.fft_sizes)
