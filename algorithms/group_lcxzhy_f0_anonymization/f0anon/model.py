# -*- coding: utf-8 -*-
"""F0 回归器：BN(256) + 目标说话人条件(247 维 one-hot) -> 4 层 FC -> logF0 + voiced logits。"""
import torch
import torch.nn as nn


class FrameF0(nn.Module):
    def __init__(self, spk_dim=247, bn_dim=256):
        super().__init__()
        self.in_proj = nn.Linear(bn_dim + spk_dim, 256)
        self.mlp = nn.Sequential(
            nn.ELU(),
            nn.Linear(256, 64), nn.ELU(),
            nn.Linear(64, 32), nn.ELU(),
            nn.Linear(32, 16), nn.ELU(),
        )
        self.f0_head = nn.Linear(16, 1)
        self.v_head = nn.Linear(16, 1)

    def forward(self, bn, spk_cond):
        """bn: (B,T,256)  spk_cond: (B,247) one-hot -> logF0 (B,T), voiced_logit (B,T)"""
        B, T, _ = bn.shape
        g = torch.cat([bn, spk_cond[:, None, :].expand(-1, T, -1)], dim=-1)
        h = self.mlp(self.in_proj(g))
        return self.f0_head(h).squeeze(-1), self.v_head(h).squeeze(-1)


@torch.no_grad()
def predict_f0(model, bn, spk_cond):
    logf0, logit = model(bn, spk_cond)
    f0 = torch.exp(logf0)
    voiced = logit > 0
    f0 = torch.where(voiced, f0, torch.zeros_like(f0))
    return f0, voiced.float()
