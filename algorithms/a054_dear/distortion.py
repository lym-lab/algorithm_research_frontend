"""可微失真层 D_AR = GN(BF(ER(·)))，模拟音频翻录 (AAAI-23 DeAR, Eq.7-11)。

三个分量都与论文一一对应：
  1) Environment Reverberation (ER): 与真实房间冲激响应 p∈P 卷积（Eq.7）
  2) Band-pass Filtering (BF): 高通 α=1 kHz -> 低通 β=4 kHz（Eq.8）
  3) Gaussian Noise (GN): 加性白噪声，σ 由 SNR~U(20,25) dB 反推（Eq.9）

三者都实现为可微算子（FFT 卷积 / 频域掩码 / 加噪），梯度可回传到 Encoder。
Enhanced DeAR 额外在每个 mini-batch 随机选一种常见失真加入失真层。
"""
from __future__ import annotations

import math
import os
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import load_audio


# --------------------------------------------------------------------------- #
# 1) 环境混响
# --------------------------------------------------------------------------- #
class IRBank(nn.Module):
    """冲激响应库 P。默认使用 openSLR RIRS（真实房间 IR，16 kHz），可自动重采样。"""

    def __init__(self, irs: Sequence[np.ndarray], sr: int, max_seconds: float = 1.0,
                 normalize: str = "peak", distances: Optional[Sequence[float]] = None):
        super().__init__()
        self.sr = sr
        max_len = int(max_seconds * sr)
        cleaned = []
        for ir in irs:
            ir = np.asarray(ir, dtype=np.float32).ravel()
            if ir.size == 0:
                continue
            ir = ir[:max_len]
            if normalize == "peak":
                # 单位峰值归一化：保持 IR 自身的直接/混响比（DRR），使卷积大致保持响度
                pk = float(np.abs(ir).max())
                if pk > 1e-8:
                    ir = ir / pk
            elif normalize == "energy":
                e = float(np.sqrt((ir.astype(np.float64) ** 2).sum()))
                if e > 1e-8:
                    ir = ir / e
            cleaned.append(torch.from_numpy(ir))
        if not cleaned:
            raise ValueError("IRBank 为空")
        self.max_len = max(int(t.numel()) for t in cleaned)
        bank = torch.zeros(len(cleaned), self.max_len)
        for i, t in enumerate(cleaned):
            bank[i, : t.numel()] = t
        self.register_buffer("bank", bank)
        self.distances = list(distances) if distances is not None else [None] * len(cleaned)

    def __len__(self) -> int:
        return self.bank.shape[0]

    @classmethod
    def from_dir(cls, root: str, sr: int, max_seconds: float = 1.0,
                 normalize: str = "peak", limit: Optional[int] = None,
                 pattern: str = "*.wav") -> "IRBank":
        import glob
        files = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
        if limit:
            files = files[:limit]
        irs = []
        for f in files:
            y, _ = load_audio(f, sr=sr, mono=True)
            irs.append(y)
        print(f"[IRBank] loaded {len(irs)} IRs from {root} (sr={sr})")
        return cls(irs, sr=sr, max_seconds=max_seconds, normalize=normalize)


class Reverb(nn.Module):
    """ER(A) = Conv(A, p)，p 从 P 中随机选取（逐样本随机）。"""

    def __init__(self, bank: IRBank, p_apply: float = 1.0, wet: float = 1.0):
        super().__init__()
        self.bank = bank
        self.p_apply = p_apply
        self.wet = wet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p_apply <= 0:
            return x
        b, c, n = x.shape
        idx = torch.randint(0, len(self.bank), (b,), device=x.device)
        ir = self.bank.bank[idx].to(x.dtype)                     # (B,T)
        if self.p_apply < 1.0:
            mask = (torch.rand(b, 1, device=x.device) < self.p_apply).to(x.dtype)
            ir = ir * mask
            # 保持直通分量，避免整批静音
            ir[:, 0] = ir[:, 0] + (1 - mask.squeeze(1)) * 1.0
        xf = x.float()
        nfft = 1
        while nfft < n + ir.shape[-1]:
            nfft *= 2
        X = torch.fft.rfft(xf, n=nfft, dim=-1)
        H = torch.fft.rfft(ir.float(), n=nfft, dim=-1).unsqueeze(1)   # (B,1,F)
        y = torch.fft.irfft(X * H, n=nfft, dim=-1)[..., :n]
        return (self.wet * y).to(x.dtype)


# --------------------------------------------------------------------------- #
# 2) 带通滤波
# --------------------------------------------------------------------------- #
class BandPass(nn.Module):
    """BF(A)=LF[HF[A, α], β]，α=1 kHz, β=4 kHz。

    mode='freq'：整段 rfft + 升余弦过渡带掩码（最锐利、最快，默认）
    mode='fir' ：窗函数 sinc FIR 卷积（与 STFT 无关，边缘更平滑）
    """

    def __init__(self, sr: int, hp: float = 1000.0, lp: float = 4000.0,
                 mode: str = "freq", transition: float = 200.0, taps: int = 511,
                 p_apply: float = 1.0):
        super().__init__()
        self.sr = sr
        self.hp = hp
        self.lp = lp
        self.mode = mode
        self.transition = transition
        self.p_apply = p_apply
        if mode == "fir":
            self.register_buffer("h_hp", self._design(sr, hp, taps, highpass=True).view(1, 1, -1))
            self.register_buffer("h_lp", self._design(sr, lp, taps, highpass=False).view(1, 1, -1))
            self.taps = taps

    # ---- FIR 设计（Blackman 窗 sinc）----
    @staticmethod
    def _design(sr: int, fc: float, taps: int, highpass: bool) -> torch.Tensor:
        m = (taps - 1) / 2
        n = np.arange(taps) - m
        fc_n = fc / sr
        h = 2 * fc_n * np.sinc(2 * fc_n * n) * np.blackman(taps)
        h = h / h.sum()
        if highpass:
            h = -h
            h[int(m)] += 1.0
        return torch.tensor(h, dtype=torch.float32)

    def _mask(self, freqs: torch.Tensor) -> torch.Tensor:
        """1.0 通过 [hp, lp]，升余弦过渡。"""
        hp, lp, tr = self.hp, self.lp, self.transition

        def ramp(f, c, rising):
            if tr <= 0:
                return (f >= c).float() if rising else (f <= c).float()
            t = (f - c) / tr + 0.5
            t = t.clamp(0.0, 1.0)
            w = 0.5 - 0.5 * torch.cos(math.pi * t)
            return w if rising else 1.0 - w

        return ramp(freqs, hp, True) * ramp(freqs, lp, False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p_apply <= 0:
            return x
        if self.mode == "fir":
            pad = self.taps // 2
            y = F.conv1d(F.pad(x.float(), (pad, pad), mode="reflect"), self.h_hp, padding=0)
            y = F.conv1d(F.pad(y, (pad, pad), mode="reflect"), self.h_lp, padding=0)
            return y[..., : x.shape[-1]].to(x.dtype)
        xf = x.float()
        n = xf.shape[-1]
        freqs = torch.fft.rfftfreq(n, 1.0 / self.sr).to(xf.device)
        X = torch.fft.rfft(xf, dim=-1)
        y = torch.fft.irfft(X * self._mask(freqs), n=n, dim=-1)
        return y.to(x.dtype)


# --------------------------------------------------------------------------- #
# 3) 高斯噪声
# --------------------------------------------------------------------------- #
class GaussianNoise(nn.Module):
    """GN(A)=A+ω, ω~N(0,σ²)；σ 由 SNR~U(snr_min, snr_max) dB 与音频功率决定。"""

    def __init__(self, snr_range: tuple[float, float] = (20.0, 25.0), p_apply: float = 1.0):
        super().__init__()
        self.snr_range = snr_range
        self.p_apply = p_apply

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p_apply <= 0:
            return x
        b = x.shape[0]
        snr = torch.empty(b, 1, 1, device=x.device).uniform_(*self.snr_range)
        power = (x.float() ** 2).mean(dim=-1, keepdim=True)
        sigma = torch.sqrt(power / (10 ** (snr / 10.0)) + 1e-12)
        noise = torch.randn_like(x.float()) * sigma
        out = x + noise.to(x.dtype)
        if self.p_apply < 1.0:
            keep = (torch.rand(b, 1, 1, device=x.device) < self.p_apply).to(x.dtype)
            out = x + (out - x) * keep
        return out


# --------------------------------------------------------------------------- #
# Enhanced DeAR：额外常见失真（每个 mini-batch 随机选一种）
# --------------------------------------------------------------------------- #
class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        return g


def diff_requant(x: torch.Tensor, bits: int = 8, levels: Optional[float] = None) -> torch.Tensor:
    L = levels if levels else (2 ** (bits - 1) - 1)
    q = torch.round(x * L) / L
    return x + (q - x).detach()          # 直通估计，可微


def diff_resample(x: torch.Tensor, ratio: float = 0.9) -> torch.Tensor:
    n = x.shape[-1]
    m = max(8, int(round(n * ratio)))
    y = F.interpolate(x, size=m, mode="linear", align_corners=False)
    return F.interpolate(y, size=n, mode="linear", align_corners=False)


def diff_dropout(x: torch.Tensor, period: int = 100) -> torch.Tensor:
    y = x.clone()
    y[..., ::period] = 0.0
    return y


def diff_median(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """中值滤波（可微：梯度流向被选中的元素）。"""
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = F.pad(x, (pad, pad), mode="reflect")
    win = xp.unfold(-1, k, 1)                 # (B,1,N,k)
    return win.median(dim=-1).values


def diff_mp3(x: torch.Tensor, sr: int, bitrate: int = 64, n_fft: int = 1024,
             hop: int = 256) -> torch.Tensor:
    """MP3 的近似可微实现：STFT 幅度按 bitrate 量化 + 保留相位。

    只用于 Enhanced 训练，评测里用的是真实 MP3 编解码。

    实现要点（踩过的坑）：**不要**写成 `qmag * exp(1j*angle(spec))`。
    `angle()` 的梯度是 1/|X|，在近零频点会爆到 inf，AMP 下半精度直接产生 NaN。
    这里改成 `spec * (qmag / |spec|)`，等价但梯度有界。
    """
    with torch.autocast(x.device.type, enabled=False):          # STFT 一律 fp32
        xf = x.float().squeeze(1)
        win = torch.hann_window(n_fft, device=xf.device, dtype=torch.float32)
        spec = torch.stft(xf, n_fft=n_fft, hop_length=hop, window=win,
                          return_complex=True, center=True)
        mag = spec.abs().clamp_min(1e-6)
        # 量化步长按目标 SNR 反推：量化误差方差 ≈ step²/12。
        # 早期版本用固定的 1–6 绝对步长，而音乐 STFT 幅度只有 ~0.8，等于把频谱全部量成 0
        # （实测 SNR 2.4 dB，属于"毁灭性失真"而非 MP3），这里改成自适应。
        snr_db = 25.0 if bitrate < 96 else 32.0
        m2 = (mag ** 2).mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        step = torch.sqrt(12.0 * m2 / (10 ** (snr_db / 10.0)))
        qmag = torch.round(mag / step) * step
        spec2 = spec * (qmag / mag)                                  # 保相位、梯度有界
        y = torch.istft(spec2, n_fft=n_fft, hop_length=hop, window=win, center=True,
                        length=xf.shape[-1])
    return y.unsqueeze(1).to(x.dtype)


class EnhancedDistortions(nn.Module):
    """在 AR 失真层之外，每个 mini-batch 随机叠加一种常见失真（Enhanced DeAR）。"""

    def __init__(self, sr: int, names: Iterable[str] = ("mp3", "resample", "dropout",
                                                        "amplitude", "requant", "median"),
                 p_apply: float = 0.5):
        super().__init__()
        self.sr = sr
        self.names = list(names)
        self.p_apply = p_apply

    def apply(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if name == "mp3":
            return diff_mp3(x, self.sr, bitrate=int(np.random.choice([64, 128])))
        if name == "resample":
            return diff_resample(x, float(np.random.choice([0.9, 0.75])))
        if name == "dropout":
            return diff_dropout(x, int(np.random.choice([100, 50])))
        if name == "amplitude":
            return x * float(np.random.choice([0.9, 0.8]))
        if name == "requant":
            return diff_requant(x, bits=8)
        if name == "median":
            return diff_median(x, 3)
        if name == "noise10":
            b = x.shape[0]
            power = (x.float() ** 2).mean(dim=-1, keepdim=True)
            sigma = torch.sqrt(power / 10.0)
            return x + torch.randn_like(x) * sigma
        if name == "noise":
            # 论文 Enhanced 版纳入"10 dB 以上的高斯噪声"；这里用 10–20 dB 随机档，
            # 比固定 10 dB 更能覆盖评测里的 10/15/20 dB 三档。
            b = x.shape[0]
            snr = torch.empty(b, 1, 1, device=x.device).uniform_(10.0, 20.0)
            power = (x.float() ** 2).mean(dim=-1, keepdim=True)
            sigma = torch.sqrt(power / (10 ** (snr / 10.0)))
            return x + torch.randn_like(x) * sigma
        if name == "noise_hard":
            # 只练最难的 10–12 dB 档：均匀采样的 10–20 dB 里 10 dB 只是边界值，
            # 实际权重太低，这一档正是与论文 Enhanced 差距最大的地方。
            b = x.shape[0]
            snr = torch.empty(b, 1, 1, device=x.device).uniform_(10.0, 12.5)
            power = (x.float() ** 2).mean(dim=-1, keepdim=True)
            sigma = torch.sqrt(power / (10 ** (snr / 10.0)))
            return x + torch.randn_like(x) * sigma
        raise ValueError(f"unknown distortion {name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.names or self.p_apply <= 0:
            return x
        if torch.rand(1).item() > self.p_apply:
            return x
        name = str(np.random.choice(self.names))
        y = self.apply(x, name)
        if not torch.isfinite(y).all():          # 数值保险：坏样本直接直通
            return x
        return y


# --------------------------------------------------------------------------- #
# 组合
# --------------------------------------------------------------------------- #
class DistortionLayer(nn.Module):
    """D_AR(·) = GN(BF(ER(·)))；可选 Enhanced 扩展。"""

    def __init__(self, sr: int = 44100, ir_bank: Optional[IRBank] = None,
                 hp: float = 1000.0, lp: float = 4000.0, snr_range: tuple = (20.0, 25.0),
                 bp_mode: str = "freq", enhanced: bool = False,
                 p_reverb: float = 1.0, p_bandpass: float = 1.0, p_noise: float = 1.0,
                 enhanced_p: float = 0.5, enhanced_ops: Sequence[str] = ()):
        super().__init__()
        self.sr = sr
        self.reverb = Reverb(ir_bank, p_apply=p_reverb) if ir_bank is not None else None
        self.bandpass = BandPass(sr, hp, lp, mode=bp_mode, p_apply=p_bandpass)
        self.noise = GaussianNoise(snr_range, p_apply=p_noise)
        self.enhanced = EnhancedDistortions(sr, enhanced_ops, p_apply=enhanced_p) if enhanced else None

    def set_difficulty(self, f: float) -> None:
        """训练 curriculum：f∈[0,1] 控制三个分量被施加的概率（1.0 = 论文设定）。"""
        f = float(max(0.0, min(1.0, f)))
        if self.reverb is not None:
            self.reverb.p_apply = f
        self.bandpass.p_apply = f
        self.noise.p_apply = f

    def forward(self, x: torch.Tensor, enhanced: Optional[bool] = None) -> torch.Tensor:
        y = x
        if self.reverb is not None:
            y = self.reverb(y)
        y = self.noise(self.bandpass(y))
        use_enh = self.enhanced is not None if enhanced is None else (enhanced and self.enhanced is not None)
        if use_enh:
            y = self.enhanced(y)
        return y
