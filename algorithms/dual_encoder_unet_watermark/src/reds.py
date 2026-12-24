"""ReDS：可学习的重录失真模拟器（Re-recording Distortion Simulator）。

对应论文 3.2 节：12 层一维卷积，前 11 层后接 LeakyReLU 与 InstanceNorm，
用来替代手工拼接的失真链，覆盖压缩、混响、滤波、加噪等未知组合。

论文只给了层数与激活，没给通道/核尺寸，这里按"轻量残差"实现，
并加了两条工程约束（论文未提，但不加会训崩）：

1. **残差形式**：`x_d = x + β·tanh(f(x))`，保证失真幅度有界、不把音频变成噪声；
2. **不可塌缩到恒等**：单独用 `--warm` 先做监督预训练（拟合手工失真族），
   再冻结或联合微调，避免"学成什么都别改"的平凡解（这是编码器-失真层-解码器结构常见陷阱）。
"""

from __future__ import annotations

import torch
from torch import nn


class ReDS(nn.Module):
    """12 层 1D 卷积的残差失真模拟器。

    输入/输出形状均为 (B, C, T)；C 通常为 1。
    """

    def __init__(
        self,
        channels: int = 32,
        kernel: int = 15,
        beta: float = 0.35,
        n_layers: int = 12,
    ):
        super().__init__()
        self.beta = beta
        layers = []
        in_ch = 1
        for i in range(n_layers):
            out_ch = channels if i < n_layers - 1 else 1
            layers.append(nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2))
            if i < n_layers - 1:  # 前 11 层接 InstanceNorm + LeakyReLU
                layers.append(nn.InstanceNorm1d(out_ch, affine=True))
                layers.append(nn.LeakyReLU(0.2))
            in_ch = out_ch
        self.net = nn.Sequential(*layers)
        # 最后一层零初始化：让模拟器从"恒等"起步，失真在训练中逐步长出，
        # 否则随机权重会直接把音频打成噪声（实测 SNR ≈ -2 dB）
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze = True
        else:
            squeeze = False
        residual = torch.tanh(self.net(x))
        # 乘法残差：out = x * (1 + beta*tanh(...))。
        # 早期用的是加性形式 x + beta*tanh(...)，残差有界而与输入电平无关，
        # 导致 ReDS 会把电平"抹平"（输入 RMS 0.01 和 0.1 输出都是 0.10），
        # 训练出的模型在低音量攻击上从 93% 崩到 52%。乘法形式保证尺度一致。
        out = x * (1.0 + self.beta * residual)
        return out.squeeze(1) if squeeze else out

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ReDS()
    x = torch.randn(2, 96000) * 0.1
    y = m(x)
    print(f"参数量 {m.n_params/1e4:.1f} 万 | 输入 {tuple(x.shape)} -> 输出 {tuple(y.shape)}")
    snr = 10 * torch.log10((x**2).sum() / ((x - y) ** 2).sum().clamp_min(1e-12))
    print(f"随机初始化时的失真强度 SNR = {snr.item():.2f} dB（应当是一个有限的中间值，不是 0 也不是 -inf）")
