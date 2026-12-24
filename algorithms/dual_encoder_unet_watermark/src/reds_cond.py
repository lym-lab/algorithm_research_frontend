"""条件化 ReDS：用 FiLM 注入失真参数。

## 为什么需要这个

原来的 `ReDS`（`src/reds.py`）是无条件的：输入只有音频，却被要求复现
"随机采样出来的那一组失真参数"。同一输入对应一族不同输出，L1 下只能收敛到族均值。

实测证据（对三个不同输入，输出 SNR 完全一致）：

| 版本 | 三个输入的输出 SNR | 幅度比 |
|---|---|---|
| 加性 `reds_100bit` | 19.0 / 19.0 / 19.0 dB | 1.01 / 1.01 / 1.01 |
| 乘法 `reds_mult` | 9.2 / 9.2 / 9.2 dB | 0.65 / 0.65 / 0.65 |

也就是说它学成了**固定滤波器**，不是模拟器。

## 为什么不能简单地把参数拼进输入

第一版条件化把参数做成常量平面拼进通道，结果**仍然塌缩**（三种参数输出都是 9.1 dB）。
原因试出来是 `InstanceNorm1d`：它减掉每通道的时间均值，而常量平面在信号主体上
贡献的正是常量偏移。实测同一段音频、条件取 0 和 1：

- 整体最大差异 0.53（几乎全来自卷积 padding 的边界效应）
- **中段最大差异 0.0136** —— 主体上条件信息基本被吃光

## 这一版：FiLM

条件不再拼进输入，而是在**每次归一化之后**注入：

```
h = InstanceNorm(h)
h = h * (1 + gamma(cond)) + beta(cond)
```

`gamma/beta` 由参数向量经线性层产生，零初始化（从"无调制"起步）。
这样条件直接作用于特征，不受归一化影响。

判据：同一段音频、不同参数，复现 SNR 应当明显不同。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FiLMNorm(nn.Module):
    """InstanceNorm + FiLM 调制（在归一化之后注入条件）。"""

    def __init__(self, ch: int, n_params: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(ch, affine=True)
        self.film = nn.Linear(n_params, ch * 2)
        # 零初始化：训练开始时调制为恒等，不破坏预训练的卷积堆
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(h)
        gamma, beta = self.film(cond).chunk(2, dim=1)  # 各 (B, C)
        return h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class ConditionalReDS(nn.Module):
    def __init__(
        self,
        channels: int = 32,
        kernel: int = 15,
        beta: float = 1.0,
        n_layers: int = 12,
        n_params: int = 3,
    ):
        super().__init__()
        self.beta_coef = beta
        self.n_params = n_params
        self.convs = nn.ModuleList()
        self.films = nn.ModuleList()
        in_ch = 1
        for i in range(n_layers):
            out_ch = channels if i < n_layers - 1 else 1
            self.convs.append(nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2))
            if i < n_layers - 1:
                self.films.append(FiLMNorm(out_ch, n_params))
            in_ch = out_ch
        self.act = nn.LeakyReLU(0.2)
        # 最后一层零初始化：从"恒等"起步
        nn.init.zeros_(self.convs[-1].weight)
        nn.init.zeros_(self.convs[-1].bias)

    @property
    def n_params_total(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        """x: (B, T) 或 (B, 1, T)；params: (B, 3) 归一化参数。"""
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze = True
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h)
            if i < len(self.films):
                h = self.act(self.films[i](h, params))
        residual = torch.tanh(h)
        # 乘法残差：保证尺度一致（加性残差会把电平抹平，见文件头说明）。
        # beta 必须取 1.0，让系数范围覆盖 [0, 2]：
        # 目标是 gain 0.1~1.0（-20~0 dB），beta=0.35 时只能表达 [0.65,1.35]，
        # 模型会直接饱和在 0.65，看起来像"参数无效"，其实是表达不出。
        out = x * (1.0 + self.beta_coef * residual)
        return out.squeeze(1) if squeeze else out
