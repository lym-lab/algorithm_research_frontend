"""水印解码器 De：从受攻击音频的 DWT 近似系数中提取 K bit 水印。

论文："decoder 也是全卷积网络，但追加 convolutional downsampling 模块与 mean 操作"。
本实现按该描述搭"学习式前端 + 解扩 + 分块积分 + 线性判决"：

    h = ConvStack(A_ac)          # 保持长度，学习带通/去混响前端
    h = h * pn(t)                # 用与编码端相同的扩频码解扩（key 派生，提取方持有）
    h = DownSample(h)            # 4 次 stride-2 卷积
    z_k = mean_{t in block_k} h  # 论文的 "mean operation"（按 bit 分块求均值）
    W' = tanh(FC(z))

* pool="bit"   ：分块均值（与 codebook 编码的 bit 承载区对齐，默认）
* pool="global"：整段均值 + 单个线性层（论文的字面写法，作消融对比；随机 W 下学不动）
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ResBlock1d, _norm, pn_code


class Decoder(nn.Module):
    def __init__(self, n_bits: int = 100, channels: int = 32, n_blocks: int = 2,
                 kernel: int = 5, norm: str = "gn", n_down: int = 4, pool: str = "bit",
                 despread: bool = True, chip: int = 8):
        super().__init__()
        self.n_bits = n_bits
        self.pool = pool
        self.despread = despread
        self.chip = chip
        p = kernel // 2
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels, kernel, padding=p),
            _norm(norm, channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock1d(channels, kernel, norm)
                                      for _ in range(n_blocks)])
        downs = []
        ch = channels
        for _ in range(n_down):
            nch = min(ch * 2, 512)
            downs += [nn.Conv1d(ch, nch, kernel_size=4, stride=2, padding=1),
                      _norm(norm, nch),
                      nn.LeakyReLU(0.2, inplace=True)]
            ch = nch
        self.down = nn.Sequential(*downs)
        self.fc = nn.Linear(ch, 1 if pool == "bit" else n_bits)
        # 解扩后的逐比特判决头（用非线性 MLP 提升对剩余干扰的抑制）
        self.bit_mlp = nn.Sequential(
            nn.Linear(1, 16), nn.LeakyReLU(0.2, inplace=True), nn.Linear(16, 1))
        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, ac: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(ac))                        # (B,C,L)
        if self.despread and self.pool == "bit":
            # 解扩 + 按 bit 交织积分：把每 bit 散布全段的码片相干累加
            pn, idx = pn_code(ac.shape[-1], self.n_bits, self.chip)
            pn = pn.to(h.device, h.dtype).view(1, 1, -1)
            y = (h * pn).mean(dim=1)                          # (B,L) 通道平均
            L = y.shape[-1]
            n_chip = L // self.chip if L >= self.chip else L
            y = y[..., : n_chip * self.chip].reshape(y.shape[0], n_chip, self.chip).mean(-1)
            nb = n_chip // self.n_bits
            if nb >= 1:
                y = y[:, : nb * self.n_bits].reshape(y.shape[0], nb, self.n_bits).mean(1)
            else:
                y = F.pad(y, (0, self.n_bits - n_chip))
            z = y                                        # (B,K)
            feats = z.unsqueeze(-1)                      # (B,K,1)
            logits = self.bit_mlp(feats).squeeze(-1)
            return torch.tanh(logits)
        h = self.down(h)                                      # (B,C,L/16)
        if self.pool == "bit":
            k = min(self.n_bits, h.shape[-1])
            z = F.adaptive_avg_pool1d(h, k)                   # 每 bit 一个积分窗
            logits = self.fc(z.transpose(1, 2)).squeeze(-1)
            if k < self.n_bits:
                logits = F.pad(logits, (0, self.n_bits - k))
        else:
            logits = self.fc(h.mean(dim=-1))
        return torch.tanh(logits)


# --------------------------------------------------------------------------- #
# RAKE：多径合并解码器（本文新增）
# --------------------------------------------------------------------------- #
class RakeDecoder(nn.Module):
    """在 J 个码片时延上分别解扩，再相干合并（RAKE）。

    动机
    ----
    真实翻录下，每个码片的多径副本落在**不同的码片时延**上。普通解扩只与
    τ=0 对齐，多径副本与 PN 不相关、能量被完全丢弃 —— 等效损失正好是 DRR。
    RAKE 在 J 个时延抽头上分别解扩（每个抽头都能捞回一份多径能量），
    再按符号相干合并，于是可用的信号能量从 |h0|² 变成约 Σ|hj|²。

    合并规则
    --------
    抽头的复/符号增益未知，因此先取能量最大的抽头作参考，再让其余抽头
    与之对齐（sign(Σ_k Z_jk · Z_ref,k)），最后等权相加。这一步不含可学习参数，
    但梯度可以通过 Z 回传到编码器。

    时延映射
    --------
    抽头 j 的时延是 j·tap_step 个码片。解扩时把 PN 右移 j·tap_step·chip 个样本；
    同时承载的比特编号也要相应整体左移（第 c 个码片实际承载 (c-j) mod K 位），
    所以取窗口 y[j : j+nb·K] 再按行 reshape。
    """

    def __init__(self, n_bits: int = 100, channels: int = 32, n_blocks: int = 2,
                 kernel: int = 5, norm: str = "gn", chip: int = 8,
                 n_taps: int = 64, tap_step: int = 1, **kw):
        super().__init__()
        self.n_bits = n_bits
        self.chip = chip
        self.n_taps = n_taps
        self.tap_step = tap_step
        p = kernel // 2
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels, kernel, padding=p),
            _norm(norm, channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock1d(channels, kernel, norm)
                                      for _ in range(n_blocks)])
        self.scale = nn.Parameter(torch.tensor(4.0))
        # 抽头权重（可学习、非负）：近似 MRC —— 让模型自己学会压低远处/噪声大的抽头
        self.tap_gain = nn.Parameter(torch.zeros(n_taps))

    def _bits_from_chips(self, y_chip: torch.Tensor, start_chip: int) -> torch.Tensor:
        nb = (y_chip.shape[-1] - start_chip) // self.n_bits
        if nb < 1:
            return torch.zeros(y_chip.shape[0], self.n_bits, device=y_chip.device)
        seg = y_chip[:, start_chip: start_chip + nb * self.n_bits]
        return seg.reshape(seg.shape[0], nb, self.n_bits).mean(1)

    def forward(self, ac: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(ac))                     # (B,C,L)
        g = h.mean(dim=1)                                  # (B,L)
        B, L = g.shape
        chip = self.chip
        pn, _ = pn_code(L, self.n_bits, chip)
        pn = pn.to(g.device, g.dtype)
        n_chip = L // chip

        Zs = []
        for j in range(self.n_taps):
            sh = j * self.tap_step * chip
            if sh >= L:
                break
            if sh == 0:
                pn_j = pn
            else:
                pn_j = torch.zeros_like(pn)
                pn_j[sh:] = pn[: L - sh]                   # PN 右移 sh（= 时延）
            y = g * pn_j.unsqueeze(0)                      # (B,L)
            y = y[..., : n_chip * chip].reshape(B, n_chip, chip).mean(-1)
            Zs.append(self._bits_from_chips(y, j * self.tap_step))
        Z = torch.stack(Zs, dim=1)                         # (B,J,K)

        with torch.no_grad():
            energy = Z.detach().abs().sum(-1)              # (B,J)
            jref = energy.argmax(-1)                       # (B,)
            Zref = Z.detach().gather(
                1, jref.view(B, 1, 1).expand(B, 1, self.n_bits)).squeeze(1)  # (B,K)
            sgn = torch.sign((Z.detach() * Zref.unsqueeze(1)).sum(-1))       # (B,J)
            sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        wt = F.softplus(self.tap_gain[: len(Zs)]).view(1, -1, 1)   # (1,J,1)
        zc = (Z * sgn.unsqueeze(-1) * wt).sum(1)                 # (B,K)
        zc = zc / wt.sum().clamp_min(1e-6)
        return torch.tanh(self.scale * zc)

        h = self.down(h)                                      # (B,C,L/16)
        if self.pool == "bit":
            k = min(self.n_bits, h.shape[-1])
            z = F.adaptive_avg_pool1d(h, k)                   # 每 bit 一个积分窗
            logits = self.fc(z.transpose(1, 2)).squeeze(-1)
            if k < self.n_bits:
                logits = F.pad(logits, (0, self.n_bits - k))
        else:
            logits = self.fc(h.mean(dim=-1))
        return torch.tanh(logits)
