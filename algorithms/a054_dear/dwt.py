"""可微 DWT / IDWT（单层，正交，periodization 模式，长度 N -> N/2）。

论文用的是 "differential (differentiable) DWT"，即固定小波基 + 可反传的线性变换，
而不是可学习的小波。这里按 filter-bank 形式实现：

    A_ac[i] = sum_n h[n] * A[(2i + n) mod N]
    A_dc[i] = sum_n g[n] * A[(2i + n) mod N]

h/g 为正交镜像滤波器组（Haar / db2 等），因而是正交变换，IDWT 即其转置：

    A[(2i + n) mod N] += h[n] * A_ac[i] + g[n] * A_dc[i]

这样保证 IDWT(DWT(x)) == x（数值误差 ~1e-7），且 ‖A_ac‖²+‖A_dc‖² = ‖x‖²。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 滤波器系数（与 PyWavelets 的 dec_lo / dec_hi 一致）----
_FILTERS = {
    # Haar
    "haar": ([1 / math.sqrt(2), 1 / math.sqrt(2)],
             [1 / math.sqrt(2), -1 / math.sqrt(2)]),
    # Daubechies-2（4 抽头）
    "db2": ([-0.12940952255126037, 0.2241438680420134,
             0.8365163037378079, 0.48296291314453416],
            [-0.48296291314453416, 0.8365163037378079,
             -0.2241438680420134, -0.12940952255126037]),
    # Daubechies-4（8 抽头）
    "db4": ([-0.010597401784997278, 0.032883011666982945,
             0.030841381835986965, -0.18703481171888114,
             -0.02798376941698385, 0.6308807679295904,
             0.7148465705525415, 0.23037781330885523],
            [-0.23037781330885523, 0.7148465705525415,
             -0.6308807679295904, -0.02798376941698385,
             0.18703481171888114, 0.030841381835986965,
             -0.032883011666982945, -0.010597401784997278]),
}


def _circular_pad(x: torch.Tensor, pad: int) -> torch.Tensor:
    if pad <= 0:
        return x
    return F.pad(x, (pad, pad), mode="circular")


class DWT1d(nn.Module):
    """单层正交 DWT。输入 (B, 1, N) 偶数长度，输出 (B,1,N/2) 两个系数张量。"""

    def __init__(self, wavelet: str = "haar"):
        super().__init__()
        if wavelet not in _FILTERS:
            raise ValueError(f"unsupported wavelet: {wavelet}. choose from {list(_FILTERS)}")
        lo, hi = _FILTERS[wavelet]
        self.wavelet = wavelet
        self.filter_len = len(lo)
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32).view(1, 1, -1))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32).view(1, 1, -1))
        # IDWT 用转置滤波器（synthesis）
        self.register_buffer("lo_s", torch.tensor(lo[::-1], dtype=torch.float32).view(1, 1, -1))
        self.register_buffer("hi_s", torch.tensor(hi[::-1], dtype=torch.float32).view(1, 1, -1))
        self.pad = self.filter_len  # 保证循环卷积窗口完整

    def _analysis(self, x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
        x = x.to(filt.dtype)
        n = x.shape[-1]
        if n % 2 != 0:
            raise ValueError("DWT 需要偶数长度输入")
        xp = _circular_pad(x, self.pad)
        y = F.conv1d(xp, filt)                      # (B,1,n+2*pad-F+1)
        y = y[..., self.pad::2]                     # 取 2i+pad 位置
        return y[..., : n // 2]

    def forward(self, x: torch.Tensor):
        return self._analysis(x, self.lo), self._analysis(x, self.hi)

    def inverse(self, ac: torch.Tensor, dc: torch.Tensor) -> torch.Tensor:
        ac = ac.to(self.lo.dtype)
        dc = dc.to(self.lo.dtype)
        n2 = ac.shape[-1]
        n = n2 * 2
        ua = torch.zeros(ac.shape[:-1] + (n,), dtype=ac.dtype, device=ac.device)
        ud = torch.zeros_like(ua)
        ua[..., 0::2] = ac
        ud[..., 0::2] = dc
        # x[k] = sum_n h[n] * u[(k-n) mod N]  ->  用翻转滤波器做循环相关
        xa = F.conv1d(_circular_pad(ua, self.pad), self.lo_s)
        xd = F.conv1d(_circular_pad(ud, self.pad), self.hi_s)
        off = self.pad - (self.filter_len - 1)      # 对齐回原时间轴
        xa = xa[..., off: off + n]
        xd = xd[..., off: off + n]
        return xa + xd

    def extra_repr(self) -> str:
        return f"wavelet={self.wavelet}, filter_len={self.filter_len}"


def test_roundtrip(wavelet: str = "haar", n: int = 4096, device: str = "cpu") -> dict:
    """自检：完美重建 + 能量守恒（正交性）。"""
    torch.manual_seed(0)
    dwt = DWT1d(wavelet).to(device)
    x = torch.randn(2, 1, n, device=device)
    ac, dc = dwt(x)
    xr = dwt.inverse(ac, dc)
    err = (x - xr).abs().max().item()
    e_in = (x ** 2).sum().item()
    e_coef = (ac ** 2 + dc ** 2).sum().item()
    return {"wavelet": wavelet, "max_abs_err": err,
            "energy_ratio": e_coef / e_in, "coef_len": ac.shape[-1]}
