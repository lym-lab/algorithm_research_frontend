"""水印编码器 En：把 K bit 水印嵌入 DWT 近似系数 A_ac，输出残差 R。

两种实现（cfg["enc_arch"]）：
  1) "concat" —— 严格按论文 Fig.3 的字面结构：把音频 A_ac 与水印平面 W 拼接后送入
     全卷积网络（1D conv + skip），网络直接输出残差。**实测在本机算力下无法收敛**
     （docs/00_开工前评估报告.md §5.2：水印作为"恒定平面"进入带归一化的卷积链后，
     其贡献被音频相关的归一化因子调制，解码器拿不到可泛化的读写通道；随机 W 训练，
     准确率长期停在 50%，而固定 W 可瞬间过拟合 → 问题在 W 的注入方式，不是容量）。
  2) "codebook"（默认）—— 保留"可学习残差 + 音频自适应调制"，但把水印经固定扩频码本
     （限带 PN 码片）显式搬到时间轴，再由音频驱动的 mask 网络做自适应幅度调制：
            code(t) = pn(t) * w[k(t)],   k(t) = floor(t * K / L)
            R(t)    = code(t) * mask(A_ac, t),  mask ∈ (0,1)
     每个 bit 在时间上有确定的承载区，解码器能获得稳定梯度；mask 仍由音频决定，
     因此"自适应修改音频"的性质与保真度调节能力都保留。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def _norm(kind: str, ch: int) -> nn.Module:
    if kind == "gn":
        return nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)
    if kind == "in":
        return nn.InstanceNorm1d(ch, affine=True)
    if kind == "bn":
        return nn.BatchNorm1d(ch)
    return nn.Identity()


class ResBlock1d(nn.Module):
    """conv-norm-act ×2 + 残差（论文的 "skip connection 相叠"）。"""

    def __init__(self, ch: int, kernel: int = 5, norm: str = "gn"):
        super().__init__()
        p = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=p),
            _norm(norm, ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(ch, ch, kernel, padding=p),
            _norm(norm, ch),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


# --------------------------------------------------------------------------- #
# PN 码本
# --------------------------------------------------------------------------- #
_PN_CACHE: Dict[tuple, tuple] = {}


def pn_code(length: int, n_bits: int, chip: int = 8, seed: int = 20230501):
    """交织式扩频码本。

    返回 (pn, idx)：
      pn[t]  ∈ {−1,+1}   每 chip 点一个码片（限带，避开 0-1 kHz 与 4 kHz 以上）
      idx[t] ∈ [0,K)     t 位置承载哪一位

    关键设计：bit 与码片位置 **交织** 分配（k = 码片序号 mod K），于是每一位的码片
    均匀散布在整段音频上，而不是占据一段连续时间。这样混响/时移对所有 bit 的影响
    一致（近似共模），解扩积分仍能复原；这是抗翻录的关键（§5.3）。
    """
    key = (length, n_bits, chip, seed)
    if key not in _PN_CACHE:
        g = torch.Generator().manual_seed(seed)
        n_chip = (length + chip - 1) // chip
        chips = torch.randint(0, 2, (n_chip,), generator=g).float() * 2 - 1
        pn = chips.repeat_interleave(chip)[:length]
        idx = (torch.arange(n_chip) % n_bits).repeat_interleave(chip)[:length]
        _PN_CACHE[key] = (pn, idx)
    pn, idx = _PN_CACHE[key]
    return pn, idx


class CodebookEncoder(nn.Module):
    """R = code(w) * mask(A_ac)，mask 由音频自适应产生（可学习）。"""

    def __init__(self, n_bits: int = 100, channels: int = 32, n_blocks: int = 4,
                 kernel: int = 5, norm: str = "gn", chip: int = 8,
                 norm_mode: str = "free", target_rms: float = 0.006,
                 gain_init: float = 0.01, mask_floor: float = 0.05,
                 wm_mode: str = "codebook", **kw):
        super().__init__()
        self.n_bits = n_bits
        self.chip = chip
        self.mask_floor = mask_floor
        self.norm_mode = norm_mode
        self.target_rms = target_rms
        p = kernel // 2
        self.mask_net = nn.Sequential(
            nn.Conv1d(1, channels, kernel, padding=p),
            _norm(norm, channels),
            nn.LeakyReLU(0.2, inplace=True),
            *[ResBlock1d(channels, kernel, norm) for _ in range(n_blocks)],
            nn.Conv1d(channels, 1, kernel, padding=p),
        )
        self.gain = nn.Parameter(torch.tensor(float(gain_init)))

    def code(self, w: torch.Tensor, length: int) -> torch.Tensor:
        pn, idx = pn_code(length, self.n_bits, self.chip)
        pn, idx = pn.to(w.device, w.dtype), idx.to(w.device)
        return pn.unsqueeze(0) * w[:, idx]

    def forward(self, ac: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        L = ac.shape[-1]
        code = self.code(w, L).unsqueeze(1)                 # (B,1,L) ∈ {-1,+1}
        mask = torch.sigmoid(self.mask_net(ac))             # (B,1,L) ∈ (0,1)
        r = code * (self.mask_floor + (1 - self.mask_floor) * mask)
        if self.norm_mode == "energy":
            rms = r.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8
            r = r / rms * self.target_rms
        else:
            r = r * self.gain
        return r

    def set_norm_mode(self, mode: str) -> None:
        self.norm_mode = mode


# --------------------------------------------------------------------------- #
# 论文式 concat 编码器（保留作对照 / 消融）
# --------------------------------------------------------------------------- #
class ConcatEncoder(nn.Module):
    def __init__(self, n_bits: int = 100, channels: int = 32, n_blocks: int = 5,
                 kernel: int = 5, norm: str = "gn", wm_mode: str = "full",
                 out_scale: float = 1.0, max_res: float = 0.3,
                 norm_mode: str = "free", target_rms: float = 0.006, **kw):
        super().__init__()
        self.n_bits = n_bits
        self.wm_mode = wm_mode
        in_ch = 1 + (n_bits if wm_mode == "full" else 1)
        p = kernel // 2
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, channels, kernel, padding=p),
            _norm(norm, channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock1d(channels, kernel, norm)
                                      for _ in range(n_blocks)])
        self.head = nn.Conv1d(channels, 1, kernel, padding=p)
        self.out_scale = out_scale
        self.max_res = max_res
        self.norm_mode = norm_mode
        self.target_rms = target_rms
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def _wm_map(self, w: torch.Tensor, length: int) -> torch.Tensor:
        b, k = w.shape
        if self.wm_mode == "full":
            return w.unsqueeze(-1).expand(b, k, length)
        reps = (length + k - 1) // k
        return w.repeat(1, reps)[:, :length].unsqueeze(1)

    def forward(self, ac: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        wm = self._wm_map(w, ac.shape[-1])
        x = self.stem(torch.cat([ac, wm], dim=1))
        x = self.blocks(x)
        r = self.head(x)
        if self.norm_mode == "energy":
            rms = r.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8
            r = r / rms * self.target_rms
        elif self.max_res and self.max_res > 0:
            r = torch.tanh(r) * self.max_res
        return r * self.out_scale

    def set_norm_mode(self, mode: str) -> None:
        self.norm_mode = mode


def build_encoder(arch: str = "codebook", **kw):
    if arch == "concat":
        return ConcatEncoder(**kw)
    return CodebookEncoder(**kw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


Encoder = CodebookEncoder
