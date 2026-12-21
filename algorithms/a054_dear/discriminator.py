"""判别器 D：区分真实 A_ac 与含水印 A^W_ac（论文 Eq.4 及对抗训练）。

论文："discriminator 也是全卷积网络，追加 downsampling 与 mean 操作做二分类"。
输出 logit（配合 softplus 形式的 log(1-D) / log(D) 损失，数值更稳）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    def __init__(self, channels: int = 32, n_down: int = 4, kernel: int = 4):
        super().__init__()
        layers = [nn.Conv1d(1, channels, kernel_size=kernel, stride=2, padding=1),
                  nn.LeakyReLU(0.2, inplace=True)]
        ch = channels
        for _ in range(n_down - 1):
            nch = min(ch * 2, 512)
            layers += [nn.Conv1d(ch, nch, kernel_size=kernel, stride=2, padding=1),
                       nn.GroupNorm(8 if nch % 8 == 0 else 1, nch),
                       nn.LeakyReLU(0.2, inplace=True)]
            ch = nch
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(ch, 1)

    def forward(self, ac: torch.Tensor) -> torch.Tensor:
        h = self.body(ac)
        return self.fc(h.mean(dim=-1)).squeeze(-1)
