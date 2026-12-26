"""Sequence decoder: window MLP, Conformer/BiGRU, learned query pooling and heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .watermarkers import PATTERN


def masked_zero(x, padding):
    return x.masked_fill(padding.unsqueeze(-1), 0)


class FeedForward(nn.Module):
    def __init__(self, dimension, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, hidden),
                                 nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, dimension),
                                 nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, p = config.d_model, config.dropout
        self.ff1, self.ff2 = (FeedForward(d, config.ff_dim, p) for _ in range(2))
        self.attention_norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, config.heads, dropout=p, batch_first=True)
        self.conv_norm = nn.LayerNorm(d)
        self.pointwise_in = nn.Conv1d(d, 2 * d, 1)
        self.depthwise = nn.Conv1d(d, d, config.kernel_size, padding=config.kernel_size // 2, groups=d)
        self.channel_norm = nn.LayerNorm(d)
        self.pointwise_out = nn.Conv1d(d, d, 1)
        self.dropout = nn.Dropout(p)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x, padding):
        x = masked_zero(x + 0.5 * self.ff1(x), padding)
        value = self.attention_norm(x)
        value, _ = self.attention(value, value, value, key_padding_mask=padding, need_weights=False)
        x = masked_zero(x + self.dropout(value), padding)
        value = self.conv_norm(x).transpose(1, 2)
        value = F.glu(self.pointwise_in(value), dim=1)
        value = value.masked_fill(padding.unsqueeze(1), 0)
        value = self.depthwise(value).transpose(1, 2)
        value = F.silu(self.channel_norm(value)).transpose(1, 2)
        value = self.pointwise_out(value).transpose(1, 2)
        x = masked_zero(x + self.dropout(value), padding)
        return masked_zero(self.final_norm(x + 0.5 * self.ff2(x)), padding)


class SlotEvidenceReadout(nn.Module):
    """Bounded bit evidence with fixed ABAB slots and optional sync-based reliability."""

    def __init__(self, messages, mode, slot_seconds=2):
        super().__init__()
        if mode not in ("uniform", "reliability"):
            raise ValueError("invalid evidence readout mode")
        self.messages, self.mode, self.slot_seconds = messages, mode, slot_seconds
        self.gain = nn.Parameter(torch.zeros(messages, 16))
        self.log_temperature = (nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))
                                if mode == "reliability" else None)
        self.register_buffer("pattern", torch.tensor(PATTERN.copy()), persistent=False)

    def forward(self, features, padding):
        # Only observed soft scores, public slot positions and padding are inputs.
        scores = features[..., :32].masked_fill(padding.unsqueeze(-1), 0)
        slots = (torch.arange(scores.shape[1], device=scores.device) // self.slot_seconds
                 % self.messages)
        valid = (slots[None, None, :] == torch.arange(self.messages, device=scores.device)[None, :, None])
        valid = valid & ~padding[:, None, :]
        if self.mode == "reliability":
            error = (scores[..., :16] - self.pattern).square().mean(dim=-1)
            log_weights = -F.softplus(self.log_temperature) * error[:, None, :]
        else:
            log_weights = torch.zeros_like(scores[..., 0])[:, None, :]
        weights = log_weights.expand(-1, self.messages, -1).masked_fill(
            ~valid, torch.finfo(scores.dtype).min).softmax(dim=-1)
        # An example may have no valid window in one slot; its residual is zero.
        weights = weights * valid
        evidence = torch.einsum("bmt,btk->bmk", weights, 2 * scores[..., 16:].clamp(0, 1) - 1)
        return evidence * self.gain, weights


class TemporalDecoder(nn.Module):
    def __init__(self, input_dim, messages, config, slot_seconds=2):
        super().__init__()
        if messages not in (1, 2):
            raise ValueError("one or two messages are supported")
        d = config.d_model
        self.input_dim, self.messages, self.trunk = input_dim, messages, config.trunk
        self.window_mlp = nn.Sequential(nn.Linear(input_dim, d), nn.SiLU(), nn.Linear(d, d))
        if config.trunk == "conformer":
            self.blocks = nn.ModuleList([ConformerBlock(config) for _ in range(config.layers)])
        else:
            self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.queries = nn.Parameter(torch.randn(messages, d) / math.sqrt(d))
        self.payload_heads = nn.ModuleList([nn.Linear(d, 16) for _ in range(messages)])
        self.presence_head = nn.Linear(d, 1)
        self.window_head = nn.Linear(d, 16)
        self.evidence_readout = (SlotEvidenceReadout(messages, config.evidence_residual, slot_seconds)
                                 if config.evidence_residual != "none" else None)

    def forward(self, features, padding_mask=None):
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(f"expected [batch,time,{self.input_dim}] features")
        if padding_mask is None:
            padding_mask = torch.zeros(features.shape[:2], dtype=torch.bool, device=features.device)
        if padding_mask.shape != features.shape[:2] or padding_mask.all(dim=1).any():
            raise ValueError("each example must have at least one valid window")
        x = masked_zero(self.window_mlp(features), padding_mask)
        if self.trunk == "conformer":
            position = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[:, None]
            scale = torch.exp(torch.arange(0, x.shape[-1], 2, device=x.device, dtype=x.dtype)
                              * (-math.log(10000.0) / x.shape[-1]))
            encoding = torch.zeros_like(x[0])
            encoding[:, 0::2] = torch.sin(position * scale)
            encoding[:, 1::2] = torch.cos(position * scale)
            x = masked_zero(x + encoding, padding_mask)
            for block in self.blocks:
                x = block(x, padding_mask)
        else:
            lengths = (~padding_mask).sum(dim=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            packed, _ = self.gru(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        attention = torch.einsum("btd,md->bmt", x, self.queries) / math.sqrt(x.shape[-1])
        attention = attention.masked_fill(padding_mask[:, None, :], float("-inf")).softmax(dim=-1)
        pooled = torch.einsum("bmt,btd->bmd", attention, x)
        logits = torch.stack([head(pooled[:, i]) for i, head in enumerate(self.payload_heads)], dim=1)
        result = {"payload": logits, "presence": self.presence_head(pooled.mean(dim=1)).squeeze(-1),
                  "window": self.window_head(x), "attention": attention}
        if self.evidence_readout is not None:
            residual, weights = self.evidence_readout(features, padding_mask)
            result["payload"] = logits + residual
            result["evidence_residual"], result["evidence_weights"] = residual, weights
        return result
