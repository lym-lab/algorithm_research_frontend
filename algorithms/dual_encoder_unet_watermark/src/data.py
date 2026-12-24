"""数据读取与合成音频。

真实数据（FMA / GTZAN / LibriSpeech）的接入放到下一步，
这里先用合成音频把链路跑通，并提供最小可用的 16-bit PCM WAV 读写。
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch


def synth_batch(
    batch: int,
    num_samples: int,
    sr: int,
    device="cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """合成类语音/音乐信号：随机基频 + 谐波 + 慢包络 + 静音段 + 底噪。"""
    g = generator
    t = torch.arange(num_samples, device=device, dtype=torch.float32) / sr
    out = torch.zeros(batch, num_samples, device=device)

    for i in range(batch):
        f0 = 80.0 + 320.0 * torch.rand(1, generator=g, device=device).item()
        n_harm = int(torch.randint(3, 7, (1,), generator=g, device=device).item())
        wave_i = torch.zeros(num_samples, device=device)
        for k in range(1, n_harm + 1):
            amp = 1.0 / (k**1.2)
            phase = 2 * math.pi * torch.rand(1, generator=g, device=device).item()
            wave_i = wave_i + amp * torch.sin(2 * math.pi * f0 * k * t + phase)

        env = 0.6 + 0.4 * torch.sin(2 * math.pi * 0.7 * t + 2 * math.pi * torch.rand(1, generator=g, device=device).item())
        wave_i = wave_i * env

        # 随机插入 1~2 段静音，模拟语音中的停顿
        for _ in range(int(torch.randint(0, 3, (1,), generator=g, device=device).item())):
            length = int(num_samples * (0.05 + 0.15 * torch.rand(1, generator=g, device=device).item()))
            start = int(torch.randint(0, max(1, num_samples - length), (1,), generator=g, device=device).item())
            wave_i[start : start + length] *= 0.02

        noise = 0.01 * torch.randn(num_samples, generator=g, device=device)
        out[i] = wave_i + noise

    out = out / out.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * 0.9
    return out


def synth_hard(
    batch: int,
    num_samples: int,
    sr: int,
    device="cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """更难的一组合成信号，用于检验泛化，不作为训练数据。

    与训练集的区别：基频范围更宽（60–600 Hz）、谐波更多、加入打击瞬态、
    动态范围更大（含极弱段），整体更接近真实音乐/语音的统计特性。
    """
    g = generator
    t = torch.arange(num_samples, device=device, dtype=torch.float32) / sr
    out = torch.zeros(batch, num_samples, device=device)

    for i in range(batch):
        f0 = 60.0 + 540.0 * torch.rand(1, generator=g, device=device).item()
        n_harm = int(torch.randint(5, 11, (1,), generator=g, device=device).item())
        wave_i = torch.zeros(num_samples, device=device)
        for k in range(1, n_harm + 1):
            amp = 1.0 / (k**1.05)
            phase = 2 * math.pi * torch.rand(1, generator=g, device=device).item()
            wave_i = wave_i + amp * torch.sin(2 * math.pi * f0 * k * t + phase)

        # 更剧烈的包络起伏 + 若干打击瞬态
        env = 0.25 + 0.75 * (0.5 + 0.5 * torch.sin(2 * math.pi * 1.6 * t + 6.28 * torch.rand(1, generator=g, device=device).item())) ** 2
        wave_i = wave_i * env
        for _ in range(int(torch.randint(2, 6, (1,), generator=g, device=device).item())):
            start = int(torch.randint(0, num_samples - 400, (1,), generator=g, device=device).item())
            click = 0.6 * torch.exp(-torch.arange(400, device=device) / 60.0)
            click = click * torch.randn(400, generator=g, device=device).sign()
            wave_i[start : start + 400] += click

        # 极弱段，制造低能量区间
        for _ in range(int(torch.randint(1, 3, (1,), generator=g, device=device).item())):
            length = int(num_samples * (0.08 + 0.2 * torch.rand(1, generator=g, device=device).item()))
            start = int(torch.randint(0, max(1, num_samples - length), (1,), generator=g, device=device).item())
            wave_i[start : start + length] *= 0.005

        noise = 0.02 * torch.randn(num_samples, generator=g, device=device)
        out[i] = wave_i + noise

    return out / out.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * 0.95


def read_wav(path: str | Path) -> tuple[torch.Tensor, int]:
    """读取 16-bit PCM WAV，返回 (单声道波形, 采样率)。"""
    with wave.open(str(path), "rb") as f:
        sr = f.getframerate()
        channels = f.getnchannels()
        width = f.getsampwidth()
        frames = f.readframes(f.getnframes())
    if width != 2:
        raise ValueError(f"仅支持 16-bit PCM，当前位宽 {width * 8}")
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(data), sr


def write_wav(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    x = wav.detach().cpu().float().flatten()
    x = x / x.abs().amax().clamp_min(1e-8) * 0.99
    pcm = (x.numpy() * 32767.0).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def resample_linear(wav: torch.Tensor, sr_from: int, sr_to: int) -> torch.Tensor:
    if sr_from == sr_to:
        return wav
    target = int(round(wav.shape[-1] * sr_to / sr_from))
    y = torch.nn.functional.interpolate(
        wav.reshape(1, 1, -1), size=target, mode="linear", align_corners=False
    )
    return y.reshape(-1)
