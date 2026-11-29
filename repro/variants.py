from types import MethodType

import torch
from torch import nn


def without_pyramid(detector):
    """Keep the official encoder and temporal detector while using the deepest feature map."""
    detector.message_head[0] = nn.Linear(512, 1024)
    for layer in detector.d_projs:
        layer.requires_grad_(False)

    def forward(self, latent):
        projected = self.proj(latent.transpose(1, 2)).transpose(1, 2)
        frame_logits = self.detect_encoder(projected).squeeze(1)
        weights = torch.sigmoid(frame_logits / 2.0).clamp(min=0.01, max=1.0)
        features = projected.unsqueeze(1)
        for layer in self.message_encoder:
            features = layer(features)
        frame_messages = self.message_head(features.squeeze(2).transpose(1, 2))
        weighted = (frame_messages * weights.unsqueeze(-1)).sum(dim=1)
        decoded = weighted / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return frame_logits, decoded.reshape(len(latent), self.nchunks, 2 ** self.nchunk_size)

    detector.forward = MethodType(forward, detector)
