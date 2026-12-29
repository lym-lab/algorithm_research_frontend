"""FreeVC-style utterance speaker encoder with a 256-D d-vector output."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .audio import log_mel_spectrogram


@dataclass
class SpeakerEncoderConfig:
    sample_rate: int = 16_000
    n_mels: int = 80
    hidden_dim: int = 256
    layers: int = 3
    embedding_dim: int = 256


class SpeakerEncoder(nn.Module):
    """Mel-LSTM d-vector encoder used as an open FreeVC-compatible substitute."""

    def __init__(self, cfg: SpeakerEncoderConfig | None = None):
        super().__init__()
        self.cfg = cfg or SpeakerEncoderConfig()
        self.lstm = nn.LSTM(self.cfg.n_mels, self.cfg.hidden_dim, self.cfg.layers,
                            batch_first=True, dropout=0.1 if self.cfg.layers > 1 else 0)
        self.projection = nn.Linear(self.cfg.hidden_dim, self.cfg.embedding_dim)

    def forward_mel(self, mel: Tensor) -> Tensor:
        _, (hidden, _) = self.lstm(mel)
        return F.normalize(self.projection(hidden[-1]), dim=-1)

    def forward(self, waveform: Tensor) -> Tensor:
        mel = log_mel_spectrogram(waveform, self.cfg.sample_rate, n_mels=self.cfg.n_mels)
        return self.forward_mel(mel)


class SpeakerTrainingHead(nn.Module):
    """Cosine classifier used only while pretraining the speaker encoder."""

    def __init__(self, embedding_dim: int, speakers: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(speakers, embedding_dim))
        self.scale = scale

    def forward(self, embedding: Tensor) -> Tensor:
        return self.scale * F.linear(F.normalize(embedding, dim=-1), F.normalize(self.weight, dim=-1))


def speaker_classification_loss(encoder: SpeakerEncoder, head: SpeakerTrainingHead,
                                waveform: Tensor, speaker_id: Tensor) -> Tensor:
    return F.cross_entropy(head(encoder(waveform)), speaker_id)
