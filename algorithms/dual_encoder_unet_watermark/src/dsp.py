"""STFT / 频带切分 / 水印比特与时间帧对齐。

本模块是整条链路的地基，复现论文时的三个易错点都集中在这里：
1. 8 kHz 分带落在第几个频率 bin；
2. 比特沿时间轴的扩展规则，必须与解码端的逐段池化严格互逆；
3. iSTFT 复用原始相位时的长度与窗函数一致性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class STFTConfig:
    """论文 3.1 节的信号参数。"""

    sample_rate: int = 48_000
    n_fft: int = 960
    hop_length: int = 480
    win_length: int = 960
    split_hz: float = 8_000.0
    duration: float = 10.0

    @property
    def num_samples(self) -> int:
        return int(round(self.sample_rate * self.duration))

    @property
    def bin_hz(self) -> float:
        return self.sample_rate / self.n_fft

    @property
    def split_bin(self) -> int:
        """低频带占 [0, split_bin)，高频带占 [split_bin, num_bins)。"""
        return int(round(self.split_hz / self.bin_hz))

    @property
    def num_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_frames(self) -> int:
        return self.num_samples // self.hop_length + 1


def hann_window(cfg: STFTConfig, device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.hann_window(cfg.win_length, periodic=True, device=device, dtype=dtype)


def stft(wav: torch.Tensor, cfg: STFTConfig) -> torch.Tensor:
    """(B, N) 或 (B, 1, N) -> 复数谱 (B, 1, F, T)。

    torch 2.x 的 stft 只接受 1D/2D 输入，这里统一压成 (B, N) 再补回通道维。
    """
    if wav.dim() == 3:
        assert wav.shape[1] == 1, "只支持单通道"
        wav = wav.squeeze(1)
    window = hann_window(cfg, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    return spec.unsqueeze(1)


def istft(spec: torch.Tensor, cfg: STFTConfig, length: int) -> torch.Tensor:
    """复数谱 (B, 1, F, T) 或 (B, F, T) -> 波形 (B, N)。"""
    if spec.dim() == 4:
        assert spec.shape[1] == 1, "只支持单通道"
        spec = spec.squeeze(1)
    window = hann_window(cfg, device=spec.device, dtype=torch.float32)
    wav = torch.istft(
        spec,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=True,
        length=length,
    )
    return wav


def magnitude_phase(wav: torch.Tensor, cfg: STFTConfig):
    spec = stft(wav, cfg)
    return spec.abs(), torch.angle(spec)


def split_bands(mag: torch.Tensor, cfg: STFTConfig):
    """幅度谱按频率切分，返回 (低频, 高频)。"""
    k = cfg.split_bin
    return mag[..., :k, :], mag[..., k:, :]


def merge_bands(low: torch.Tensor, high: torch.Tensor, cfg: STFTConfig) -> torch.Tensor:
    assert low.shape[-2] + high.shape[-2] == cfg.num_bins, "频带 bin 数与 n_fft 不匹配"
    return torch.cat([low, high], dim=-2)


def bit_frame_index(num_bits: int, num_frames: int, device=None,
                    layout: str = "block") -> torch.Tensor:
    """第 t 帧承载第几个比特。

    layout="block"       连续分段：bit = ⌊t·L/T⌋，每个比特占约 T/L 个连续帧
    layout="interleave"  交错跳频：bit = t mod L，每个比特分散在整段时间轴上

    交错布局的意义：回声是延迟 1–2 s 的副本，若比特占连续帧，
    副本会整段落到别的比特区间形成串扰；比特分散后，副本只是把同一比特
    在别处重复一遍，解码端取均值反而有增益。
    """
    t = torch.arange(num_frames, device=device)
    if layout == "interleave":
        return t % num_bits
    return (t * num_bits) // num_frames


def segment_bounds(num_bits: int, num_frames: int, device=None) -> torch.Tensor:
    """每个比特占据的帧区间 [start, end)，返回 (num_bits, 2)。

    采用均匀划分而非固定步长，避免 num_bits 不能整除帧数时末段为空。
    """
    i = torch.arange(num_bits + 1, device=device) * num_frames
    bounds = torch.div(i + num_bits - 1, num_bits, rounding_mode="floor")  # ceil(i*T/L)
    return torch.stack([bounds[:-1], bounds[1:]], dim=-1)


def expand_bits(bits: torch.Tensor, num_frames: int, height: int | None = None,
                layout: str = "block") -> torch.Tensor:
    """把 (B, L) 的比特序列沿时间轴重复扩展。

    返回 (B, 1, T)；给定 height 时广播为 (B, 1, H, T)。
    """
    if bits.dim() == 3:
        bits = bits.squeeze(1)
    num_bits = bits.shape[-1]
    idx = bit_frame_index(num_bits, num_frames, bits.device, layout)
    out = bits[..., idx]  # (B, T)
    out = out.unsqueeze(1)
    if height is not None:
        out = out.unsqueeze(-2).expand(-1, -1, height, -1)
    return out


def local_max_pool(x: torch.Tensor, num_bits: int, layout: str = "block") -> torch.Tensor:
    """论文的解码端比特提取：每段取绝对值最大处的（带符号）取值。

    x: (B, T) 或 (B, 1, T) 的逐帧证据；返回 (B, num_bits)。
    并列最大值时取平均，保证对输入可微。
    """
    if x.dim() == 3:
        x = x.squeeze(1)
    b, t = x.shape
    idx = bit_frame_index(num_bits, t, x.device, layout)
    idx_exp = idx.unsqueeze(0).expand(b, -1)

    abs_x = x.abs()
    seg_max = torch.full((b, num_bits), -1e9, device=x.device, dtype=x.dtype)
    seg_max = seg_max.scatter_reduce(1, idx_exp, abs_x, reduce="amax", include_self=True)

    hit = (abs_x >= seg_max.gather(1, idx_exp)).to(x.dtype)
    num = torch.zeros(b, num_bits, device=x.device, dtype=x.dtype).scatter_add(
        1, idx_exp, x * hit
    )
    den = torch.zeros(b, num_bits, device=x.device, dtype=x.dtype).scatter_add(
        1, idx_exp, hit
    )
    return num / den.clamp_min(1.0)


def segment_mean(x: torch.Tensor, num_bits: int, layout: str = "block") -> torch.Tensor:
    """备用池化方式，用于消融对比 local max pooling。"""
    if x.dim() == 3:
        x = x.squeeze(1)
    b, t = x.shape
    idx = bit_frame_index(num_bits, t, x.device, layout).unsqueeze(0).expand(b, -1)
    out = torch.zeros(b, num_bits, device=x.device, dtype=x.dtype)
    out = out.scatter_add(1, idx, x)
    cnt = torch.zeros(b, num_bits, device=x.device, dtype=x.dtype).scatter_add(
        1, idx, torch.ones_like(x)
    )
    return out / cnt.clamp_min(1.0)


def bits_to_pm1(bits: torch.Tensor) -> torch.Tensor:
    """{0,1} -> {-1,+1}。"""
    return bits * 2.0 - 1.0


def pm1_to_bits(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).to(torch.float32)


def fit_length(wav: torch.Tensor, num_samples: int) -> torch.Tensor:
    """裁剪或循环补齐到固定长度，保证 (B, N)。"""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    n = wav.shape[-1]
    if n >= num_samples:
        return wav[..., :num_samples]
    reps = math.ceil(num_samples / n)
    return wav.repeat(1, reps)[..., :num_samples]
