from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import DetectorConfig, EmbedderConfig, MaskMarkConfig, STFTConfig
from .keys import matching_score
from .stft import STFT


class ConformerBlock(nn.Module):
    '''Macaron block. Share the two FFN passes within (not across) blocks.

    The paper does not specify internal projection widths. Bottleneck attention
    and GLU convolutions keep the 576-wide residual stream within budget.
    '''

    def __init__(self, config: EmbedderConfig = EmbedderConfig()) -> None:
        super().__init__()
        width, inner = config.d_model, config.conv_dim
        self.heads = config.num_heads
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(5))
        self.ffn = nn.Sequential(nn.Linear(width, config.ffn_dim), nn.SiLU(),
                                 nn.Linear(config.ffn_dim, width))
        self.qkv = nn.Linear(width, 3 * config.attention_dim)
        self.project = nn.Linear(config.attention_dim, width)
        self.conv = nn.Sequential(
            nn.Conv1d(width, 2 * inner, 1), nn.GLU(dim=1),
            nn.Conv1d(inner, inner, config.kernel_size, padding=config.kernel_size // 2, groups=inner),
            nn.BatchNorm1d(inner), nn.SiLU(), nn.Conv1d(inner, width, 1),
        )

    def forward(self, frames: Tensor) -> Tensor:
        batch, length, _ = frames.shape
        frames = frames + 0.5 * self.ffn(self.norms[0](frames))
        packed = self.qkv(self.norms[1](frames)).reshape(batch, length, 3, self.heads, -1)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(query, key, value)
        frames = frames + self.project(context.transpose(1, 2).reshape(batch, length, -1))
        conv_input = self.norms[2](frames).transpose(1, 2)
        if self.training and batch * length == 1:
            conv_input = F.pad(conv_input, (0, 1))
        frames = frames + self.conv(conv_input)[..., :length].transpose(1, 2)
        return self.norms[4](frames + 0.5 * self.ffn(self.norms[3](frames)))


class MaskMarkEmbedder(nn.Module):
    '''14,319,201 trainable parameters by default. Mask layout: [B,T,F].'''

    def __init__(self, config: EmbedderConfig = EmbedderConfig(), stft: STFTConfig = STFTConfig()) -> None:
        super().__init__()
        self.stft = STFT(stft)
        self.floor = config.mask_floor
        bins = stft.n_fft // 2 + 1
        self.input = nn.Linear(bins + 512, config.d_model)
        self.blocks = nn.Sequential(*(ConformerBlock(config) for _ in range(config.layers)))
        self.output = nn.Linear(config.d_model, bins)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, audio: Tensor, key: Tensor, return_mask: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if audio.ndim != 2 or key.shape != (audio.size(0), 512):
            raise ValueError('Expected audio [B,N] and keys [B,512]')
        spectrum = self.stft(audio).transpose(1, 2)
        repeated = key.to(audio.device).float().unsqueeze(1).expand(-1, spectrum.size(1), -1)
        features = self.input(torch.cat((spectrum.abs(), repeated), dim=-1))
        raw = self.output(self.blocks(features)).float()
        mask = F.softplus(raw + 0.5413248546).clamp_min(self.floor)
        marked = self.stft.inverse((spectrum * mask).transpose(1, 2), audio.size(-1))
        return (marked, mask) if return_mask else marked


class MaskMarkDetector(nn.Module):
    '''5,138,400 parameters. Read full windows on the stride-eight time grid.'''

    def __init__(self, config: DetectorConfig = DetectorConfig(), stft: STFTConfig = STFTConfig()) -> None:
        super().__init__()
        self.stft = STFT(stft)
        self.window_frames = config.window_frames
        bins, previous = stft.n_fft // 2 + 1, 1
        layers = []
        for index, channels in enumerate(config.channels):
            layers.extend([nn.Conv2d(previous, channels, 5, (2, 2 if index < 3 else 1), 2),
                           nn.BatchNorm2d(channels), nn.LeakyReLU(0.2)])
            previous, bins = channels, (bins + 1) // 2
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(previous, 512, kernel_size=(bins, self.window_frames),
                              stride=(1, config.stride_frames))

    def forward(self, audio: Tensor) -> Tensor:
        magnitude = self.stft(audio).abs().unsqueeze(1) if audio.ndim == 2 else audio
        if magnitude.ndim != 4 or magnitude.shape[1:3] != (1, self.stft.config.n_fft // 2 + 1):
            raise ValueError('Expected waveform [B,N] or magnitude [B,1,F,T]')
        features = self.features(magnitude.float())  # [B,C,F,T]
        if features.size(-1) < self.window_frames:
            features = F.pad(features, (0, self.window_frames - features.size(-1)))
        return self.head(features).squeeze(2).float()


class MaskMarkSystem(nn.Module):
    def __init__(self, config: MaskMarkConfig = MaskMarkConfig()) -> None:
        super().__init__()
        self.embedder = MaskMarkEmbedder(config.embedder, config.stft)
        self.detector = MaskMarkDetector(config.detector, config.stft)

    def forward(self, audio: Tensor, key: Tensor, channel: nn.Module | None = None) -> tuple[Tensor, Tensor]:
        marked = self.embedder(audio, key)
        return marked, self.detector(channel(marked) if channel is not None else marked)

    @torch.no_grad()
    def score(self, audio: Tensor, key: Tensor) -> Tensor:
        return matching_score(self.detector(audio), key)
