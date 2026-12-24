"""论文 4.1 节的攻击集。

论文是 10 类 22 组，这里先实现其中不依赖外部编码器的 9 类；
MP3 压缩需要 ffmpeg，留到评估阶段接（见 README 的 TODO）。

所有函数都作用在 (B, N) 的 float32 波形上，方便直接接入训练与评估。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

ATTACK_LIST = [
    "awgn",
    "fade",
    "echo",
    "lowpass",
    "resample",
    "volume",
    "requantize",
    "median",
]


def awgn(x: torch.Tensor, snr_db: float, generator=None) -> torch.Tensor:
    power = (x**2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noise_power = power / (10 ** (snr_db / 10))
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    noise = noise * noise_power.sqrt()
    return x + noise


def environment_noise(x: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """环境噪声叠加，noise 需与 x 等长或可循环补齐。"""
    if noise.shape[-1] < x.shape[-1]:
        reps = math.ceil(x.shape[-1] / noise.shape[-1])
        noise = noise.repeat(1, reps)
    noise = noise[..., : x.shape[-1]]
    sig_power = (x**2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noi_power = (noise**2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (sig_power / (10 ** (snr_db / 10)) / noi_power).sqrt()
    return x + noise * scale


def fade(x: torch.Tensor, shape: str = "linear", ratio: float = 0.5) -> torch.Tensor:
    """淡入淡出攻击，两端各占 ratio/2 的时长。"""
    n = x.shape[-1]
    seg = max(1, int(n * ratio / 2))
    ramp = torch.linspace(0.0, 1.0, seg, device=x.device, dtype=x.dtype)

    if shape == "linear":
        curve = ramp
    elif shape == "exponential":
        # 论文的 5 种形状之一（linear / exponential / quarter sine / half sine / logarithmic）
        curve = torch.expm1(ramp * 3.0) / math.expm1(3.0)
    elif shape == "quadratic":
        curve = ramp**2
    elif shape == "sine":
        curve = torch.sin(ramp * math.pi / 2)
    elif shape == "half_sine":
        curve = torch.sin(ramp * math.pi)
    elif shape == "logarithmic":
        curve = torch.log1p(9 * ramp) / math.log(10.0)
    else:
        raise ValueError(f"unknown fade shape: {shape}")

    env = torch.ones(n, device=x.device, dtype=x.dtype)
    env[:seg] = curve
    env[-seg:] = curve.flip(0)
    return x * env


def echo(x: torch.Tensor, sr: int, delay_ms: float = 1000.0, strength: float = 0.5) -> torch.Tensor:
    delay = int(sr * delay_ms / 1000.0)
    if delay <= 0 or delay >= x.shape[-1]:
        return x
    out = x.clone()
    out[..., delay:] = out[..., delay:] + strength * x[..., :-delay]
    return out


def _lowpass_kernel(cutoff_hz: float, sr: int, taps: int = 101, device=None, dtype=None):
    t = torch.arange(taps, device=device, dtype=dtype) - (taps - 1) / 2
    fc = cutoff_hz / sr
    h = 2 * fc * torch.sinc(2 * fc * t)
    h = h * torch.hamming_window(taps, periodic=False, device=device, dtype=dtype)
    return h / h.sum()


def lowpass(x: torch.Tensor, sr: int, cutoff_hz: float = 4000.0, taps: int = 101) -> torch.Tensor:
    h = _lowpass_kernel(cutoff_hz, sr, taps, device=x.device, dtype=x.dtype)
    y = F.conv1d(x.unsqueeze(1), h.view(1, 1, -1), padding=taps // 2).squeeze(1)
    return y[..., : x.shape[-1]]


def resample(x: torch.Tensor, sr: int, ratio: float = 0.5) -> torch.Tensor:
    """降采样到 ratio 倍再插值回原长度，模拟重采样链路。"""
    target = max(16, int(x.shape[-1] * ratio))
    y = F.interpolate(x.unsqueeze(1), size=target, mode="linear", align_corners=False)
    y = F.interpolate(y, size=x.shape[-1], mode="linear", align_corners=False)
    return y.squeeze(1)


def volume(x: torch.Tensor, factor: float = 0.5) -> torch.Tensor:
    return x * factor


def requantize(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    levels = 2 ** (bits - 1)
    peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    norm = x / peak
    quant = torch.round(norm * levels).clamp(-levels, levels - 1) / levels
    return quant * peak


def median(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    pad = k // 2
    y = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
    frames = y.unfold(-1, k, 1)  # (B,1,N,k)
    return frames.median(dim=-1).values.squeeze(1)


def mp3_compress(x: torch.Tensor, sr: int, bitrate: int = 128, quality: int = 2) -> torch.Tensor:
    """MP3 有损压缩（论文 AMP：64 / 128 kbps）。

    真实音频传输里最常见的损耗，也是我们之前评测集里缺的一项。
    编码用 lameenc，解码走 soundfile（libsndfile 1.2+ 支持 MP3 读）。
    """
    import io

    import lameenc
    import soundfile as sf

    out = []
    for i in range(x.shape[0]):
        pcm = (x[i].detach().cpu().clamp(-1.0, 1.0) * 32767.0).short().numpy()
        enc = lameenc.Encoder()
        enc.set_bit_rate(bitrate)
        enc.set_in_sample_rate(int(sr))
        enc.set_channels(1)
        enc.set_quality(quality)
        data = enc.encode(pcm.tobytes()) + enc.flush()
        y, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        t = torch.from_numpy(y).to(x.dtype)
        # MP3 编解码有约 1100 样本的固定延迟（48 kHz 实测）。不补偿的话逐样本完全错位，
        # 测出来的"鲁棒性"其实是时间偏移而非压缩损伤。用全长互相关找延迟。
        a = x[i].detach().float().cpu()  # 互相关在 CPU 上算，避免设备混用
        n = a.shape[-1]
        t = t.detach().float().cpu()
        nfft = 1 << (2 * n - 1).bit_length()
        cc = torch.fft.irfft(
            torch.fft.rfft(a, nfft).conj() * torch.fft.rfft(t[:n], nfft), nfft
        )
        lag = int(torch.argmax(cc))
        if lag > nfft // 2:
            lag -= nfft
        if lag > 0:
            t = torch.cat([t[lag:], torch.zeros(lag, dtype=t.dtype)])
        elif lag < 0:
            t = torch.cat([torch.zeros(-lag, dtype=t.dtype), t[:lag]])
        out.append(t[: x.shape[-1]])
    return torch.stack(out).to(x.device)


def apply_attack(name: str, x: torch.Tensor, sr: int, **kwargs) -> torch.Tensor:
    if name == "awgn":
        return awgn(x, kwargs.get("snr_db", 20.0))
    if name == "fade":
        return fade(x, kwargs.get("shape", "linear"), kwargs.get("ratio", 0.5))
    if name == "echo":
        return echo(x, sr, kwargs.get("delay_ms", 1000.0), kwargs.get("strength", 0.5))
    if name == "lowpass":
        return lowpass(x, sr, kwargs.get("cutoff_hz", 4000.0))
    if name == "resample":
        return resample(x, sr, kwargs.get("ratio", 0.5))
    if name == "volume":
        return volume(x, kwargs.get("factor", 0.5))
    if name == "requantize":
        return requantize(x, kwargs.get("bits", 8))
    if name == "median":
        return median(x, kwargs.get("k", 5))
    if name == "mp3":
        return mp3_compress(x, sr, kwargs.get("bitrate", 128))
    if name == "env_noise":
        return environment_noise(x, kwargs["noise"], kwargs.get("snr_db", 20.0))
    raise ValueError(f"unknown attack: {name}")


def paper_grid(sr: int, noise_bank=None):
    """严格按论文 Table 1 的 10 类攻击组织评测网格。

    与 legacy 网格的差异：
      · 补上 AMP（MP3 64/128 kbps）—— 之前完全缺失，这是真实场景最常见的损耗；
      · 补上 AEN（环境噪声 20 dB）—— 需要外部噪声样本，传入 noise_bank 才生效；
      · fade 形状按论文用 exponential 取代 quadratic，sine 对应 quarter sine。
    """
    grid = []
    for snr in (20, 30, 40, 50):
        grid.append(("awgn", {"snr_db": snr}))
    if noise_bank is not None:
        for i, noise in enumerate(noise_bank):
            grid.append(("env_noise", {"noise": noise, "snr_db": 20.0, "tag": f"env{i}"}))
    for shape in ("linear", "exponential", "sine", "half_sine", "logarithmic"):
        grid.append(("fade", {"shape": shape, "ratio": 0.5}))
    grid.append(("echo", {"delay_ms": 1000.0, "strength": 0.5}))
    grid.append(("echo", {"delay_ms": 2000.0, "strength": 0.5}))
    grid.append(("lowpass", {"cutoff_hz": 4000.0}))
    grid.append(("resample", {"ratio": 0.5}))
    grid.append(("volume", {"factor": 0.5}))
    grid.append(("volume", {"factor": 0.1}))
    grid.append(("requantize", {"bits": 8}))
    grid.append(("median", {"k": 5}))
    grid.append(("mp3", {"bitrate": 64}))
    grid.append(("mp3", {"bitrate": 128}))
    return grid


def default_grid(sr: int):
    """对应论文 Table 1 的攻击参数组合。"""
    grid = []
    for snr in (20, 30, 40, 50):
        grid.append(("awgn", {"snr_db": snr}))
    for shape in ("linear", "quadratic", "sine", "half_sine", "logarithmic"):
        grid.append(("fade", {"shape": shape, "ratio": 0.5}))
    grid.append(("echo", {"delay_ms": 1000.0, "strength": 0.5}))
    grid.append(("echo", {"delay_ms": 2000.0, "strength": 0.5}))
    grid.append(("lowpass", {"cutoff_hz": 4000.0}))
    grid.append(("resample", {"ratio": 0.5}))
    grid.append(("volume", {"factor": 0.5}))
    grid.append(("volume", {"factor": 0.1}))
    grid.append(("requantize", {"bits": 8}))
    grid.append(("median", {"k": 5}))
    return grid
