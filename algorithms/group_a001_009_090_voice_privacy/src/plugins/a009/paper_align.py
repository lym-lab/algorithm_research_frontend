"""a009 的"论文对齐版" UFP（Alg.1/2/3）——不改上游 third_party/Enkidu，只在 adapter 层启用。

严格对照论文 Alg.1 / Alg.2 / Eq.3 与上游 `enkidu.py`：
1. **δ 初始化**：论文 Alg.1 为 `N(0, 1)`；
2. **Tiler（Alg.2）**：先对 `(δ_r, δ_i)` 做 `FreqSmoother(k=5)`，训练时启用随机时间偏移与帧掩蔽
   `mask_ratio=0.3`，部署时满帧平铺（`mask_ratio=0.0, random_offset=False`，覆盖尾部余数帧）；
3. **损失（Eq.3）**：`L = L_fea(E(x), E(x̃)) + λ·L_per(x, x̃)`，其中破坏特征损失
   `L_fea = 1 - MSE(E(x), E(x̃))`（与上游 `enkidu.py:267` 一致：最小化 L 即**最大化**声纹 L2 距离）；
4. **范数约束**：可选 `‖δ‖∞ ≤ ε` 逐步投影；
5. **工程优化**：预计算干净样本 `E(x)`（省 50% 计算），逐条 `(loss / N).backward()` 累加梯度
   （与 Alg.1 `∇ ← ∇ + ∇L` 数学等价，避免 70 张反传图同时常驻内存导致 15 GB OOM）。
"""
from __future__ import annotations

import math
import random
import time

import torch
import torch.nn.functional as F

# L4 Enkidu-Plus 递进消融模式映射：(use_band_mask, use_energy_gate, use_eot)
PLUS_MODES: dict[str, tuple[bool, bool, bool]] = {
    "paper": (False, False, False),
    "paper_band": (True, False, False),
    "paper_band_gate": (True, True, False),
    "paper_plus": (True, True, True),
}


def freq_smooth(delta: torch.Tensor, k: int = 5) -> torch.Tensor:
    """沿时间维做 k 点滑动平均（论文 Alg.2 的 FreqSmoother）。delta: [1, F, L]。"""
    if k <= 1:
        return delta
    d = delta.reshape(-1, 1, delta.shape[-1])
    pad = k // 2
    d = F.pad(d, (pad, pad), mode="replicate")
    w = torch.ones(1, 1, k, device=delta.device, dtype=delta.dtype) / k
    return F.conv1d(d, w).reshape(delta.shape)


def tile(delta: torch.Tensor, frames: int, offset: int = 0) -> torch.Tensor:
    """满帧平铺（论文 Eq.10 的 `δ[:, m mod L]`），尾部余数帧也覆盖。"""
    L = delta.shape[-1]
    idx = (torch.arange(frames, device=delta.device) + offset) % L
    return delta[..., idx]


def add_noise_paper(enkidu, waveform, d_r: torch.Tensor, d_i: torch.Tensor,
                    level: float | None = None, random_offset: bool = True,
                    mask_ratio: float = 0.0) -> torch.Tensor:
    """按论文 Alg.2 Tiler 把平滑后的 δ 平铺到整段频谱，再 iSTFT 回波形。"""
    x = waveform.reshape(1, -1).to(enkidu.device)
    stft = torch.stft(x, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                      win_length=enkidu.win_length, return_complex=True,
                      window=enkidu.window)
    frames = stft.shape[-1]
    L = d_r.shape[-1]
    off = random.randint(0, L - 1) if random_offset else 0
    r = tile(freq_smooth(d_r), frames, off)[..., :frames]
    i = tile(freq_smooth(d_i), frames, off)[..., :frames]
    if mask_ratio > 0.0 and frames > 1:
        n_blocks = max(1, (frames + L - 1) // L)
        keep = (torch.rand(n_blocks, device=enkidu.device) >= mask_ratio)
        if not keep.any():
            keep[random.randint(0, n_blocks - 1)] = True
        mask = keep.repeat_interleave(L)[:frames].to(r.dtype).view(1, 1, frames)
        r = r * mask
        i = i * mask
    lvl = enkidu.noise_level if level is None else level
    out = torch.complex(stft.real + r * lvl, stft.imag + i * lvl)
    y = torch.istft(out, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                    win_length=enkidu.win_length, window=enkidu.window,
                    length=x.shape[-1])
    return y.reshape(1, -1).clamp(-1.0, 1.0).to(waveform.device)


def train_paper(enkidu, audios, lambda_perceptual: float = 0.1,
                eps: float | None = None, quiet: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """论文 Alg.1：δ~N(0,1)，Adam，L = (1 - MSE(E(x), E(x̃))) + λ·L_per，逐条累积梯度。"""
    from third_party.Enkidu.core.enkidu import Enkidu

    F_bins = enkidu.n_fft // 2 + 1
    L = enkidu.frame_length
    d_r = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    d_i = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    if eps is not None:
        with torch.no_grad():
            d_r.clamp_(-eps, eps)
            d_i.clamp_(-eps, eps)
    opt = torch.optim.Adam([d_r, d_i], lr=enkidu.alpha, weight_decay=enkidu.decay)

    # 预计算所有干净音频的 embedding（常量，无需每步重算，省一半 CPU 时间）
    audios_dev = [x.reshape(1, -1).to(enkidu.device) for x in audios]
    with torch.no_grad():
        clean_embs = [Enkidu.extract_embedding(x, enkidu.model, enkidu.device).detach() for x in audios_dev]

    n = max(len(audios_dev), 1)
    t0 = time.time()
    history = []

    for step in range(enkidu.steps):
        opt.zero_grad()
        loss_sum = 0.0
        cos_sum = 0.0
        for x, e in zip(audios_dev, clean_embs):
            y = add_noise_paper(enkidu, x, d_r, d_i, random_offset=True,
                                mask_ratio=getattr(enkidu, "mask_ratio", 0.3))
            eh = Enkidu.extract_embedding(y, enkidu.model, enkidu.device)
            # 论文 Eq.3 破坏特征损失：最大化 L2 距离 => 最小化 (1 - MSE)（与上游 enkidu.py:267 一致）
            lfea = 1.0 - F.mse_loss(e, eh)
            lper = Enkidu.perceptual_loss(x, y)
            loss_i = lfea + lambda_perceptual * lper
            # 按 Alg.1 `∇ ← ∇ + ∇L` 直接累加梯度（不除 n，避免被 Adam weight_decay=0.2 压过）
            loss_i.backward()
            loss_sum += float(loss_i.detach().item())
            cos_sum += float(F.cosine_similarity(e, eh.detach()).mean().item())
        opt.step()
        if eps is not None:
            with torch.no_grad():
                d_r.clamp_(-eps, eps)
                d_i.clamp_(-eps, eps)
        mean_loss = loss_sum / n
        mean_cos = cos_sum / n
        history.append({"step": step + 1, "loss": round(mean_loss, 4), "cos_sim": round(mean_cos, 4)})
        if not quiet and ((step + 1) % 5 == 0 or step == 0 or step + 1 == enkidu.steps):
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (enkidu.steps - step - 1)
            print(f"[paper] step {step + 1}/{enkidu.steps} loss={mean_loss:.4f} "
                  f"cos={mean_cos:.4f} elapsed={elapsed:.1f}s eta={eta:.0f}s", flush=True)

    meta = {
        "align": "paper",
        "init": "normal(0,1)",
        "loss": "1 - mse(e, eh) + lambda*lper",
        "smoother": "freq_smooth(k=5)",
        "tiling": "full-frame mod",
        "temporal_aug": True,
        "mask_ratio_train": getattr(enkidu, "mask_ratio", 0.3),
        "eps": eps,
        "final_loss": history[-1]["loss"] if history else None,
        "final_train_cos": history[-1]["cos_sim"] if history else None,
        "delta_absmax": round(float(max(d_r.abs().max(), d_i.abs().max())), 4),
    }
    return d_r.detach(), d_i.detach(), meta


# =====================================================================
# L4 主线（BX-6）：Enkidu-Plus
#   1) 余弦滚降核心共振峰频带掩码 M(f) (300-3600 Hz 通带, 200-300/3600-3900 过渡带)
#   2) 无参数语音短时能量包络门控 g(t) (静音帧衰减至 g_min=0.03，防降噪泄密 & 消底噪)
#   3) 离线可微信道变换期望优化 EoT (恒等 / 8k重采样 / 随机LPF / 软谱门限 / STE量化)
# =====================================================================

def formant_band_mask(
    n_fft: int = 1024,
    sr: int = 16000,
    f_lo_stop: float = 200.0,
    f_lo_pass: float = 300.0,
    f_hi_pass: float = 3600.0,
    f_hi_stop: float = 3900.0,
    normalize_energy: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """构造 [1, F_bins, 1] 余弦滚降核心共振峰频带掩码（避免矩形截断吉布斯振铃）。

    当 `normalize_energy=True` 时执行等能量频带重分配（除以 sqrt(mean(M^2)) ≈ 1.53x），
    保持与全频带相同的总扰动功率预算，同时阻带 (<200 Hz 与 >3900 Hz) 严格为 0。
    """
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=device, dtype=dtype)
    mask = torch.zeros_like(freqs)

    pass_sel = (freqs >= f_lo_pass) & (freqs <= f_hi_pass)
    mask[pass_sel] = 1.0

    lo_sel = (freqs >= f_lo_stop) & (freqs < f_lo_pass)
    if lo_sel.any() and f_lo_pass > f_lo_stop:
        t = (freqs[lo_sel] - f_lo_stop) / (f_lo_pass - f_lo_stop)
        mask[lo_sel] = 0.5 * (1.0 - torch.cos(math.pi * t))

    hi_sel = (freqs > f_hi_pass) & (freqs <= f_hi_stop)
    if hi_sel.any() and f_hi_stop > f_hi_pass:
        t = (freqs[hi_sel] - f_hi_pass) / (f_hi_stop - f_hi_pass)
        mask[hi_sel] = 0.5 * (1.0 + torch.cos(math.pi * t))

    if normalize_energy:
        rms = torch.sqrt(mask.pow(2).mean() + 1e-8)
        mask = mask / rms

    return mask.view(1, -1, 1)


def speech_envelope_gate(
    stft_clean: torch.Tensor,
    band_mask: torch.Tensor | None = None,
    g_min: float = 0.03,
    p_lo: float = 0.15,
    p_hi: float = 0.85,
    smooth_k: int = 3,
) -> torch.Tensor:
    """无参数语音能量包络门控 g(t) ∈ [g_min, 1.0]，形状 [1, 1, T]，在线耗时 <0.15 ms。"""
    power = stft_clean.real.pow(2) + stft_clean.imag.pow(2)  # [1, F, T]
    if band_mask is not None:
        w = band_mask.to(device=power.device, dtype=power.dtype)
        e = torch.sqrt((power * w).sum(dim=1, keepdim=True) / (w.sum() + 1e-8) + 1e-12)
    else:
        e = torch.sqrt(power.mean(dim=1, keepdim=True) + 1e-12)

    flat = e.reshape(-1)
    q_lo = torch.quantile(flat, p_lo)
    q_hi = torch.quantile(flat, p_hi)
    denom = q_hi - q_lo
    if float(denom.item()) < 1e-7:
        return torch.full_like(e, float(g_min))

    g = torch.clamp((e - q_lo) / (denom + 1e-8), min=float(g_min), max=1.0)
    if smooth_k > 1 and g.shape[-1] >= smooth_k:
        pad = smooth_k // 2
        g_pad = F.pad(g, (pad, pad), mode="replicate")
        k = torch.ones((1, 1, smooth_k), device=g.device, dtype=g.dtype) / float(smooth_k)
        g = F.conv1d(g_pad, k).clamp(float(g_min), 1.0)
    return g


def _diff_sinc_lowpass(y: torch.Tensor, sr: int, cutoff_hz: float, taps: int = 65) -> torch.Tensor:
    """可微窗函数 sinc 低通滤波（Hamming 窗，保持长度 [1, N] 不变）。"""
    half = taps // 2
    n = torch.arange(-half, half + 1, device=y.device, dtype=y.dtype)
    fc = float(cutoff_hz) / float(sr)
    # torch.sinc(x) = sin(pi*x)/(pi*x)
    h = 2.0 * fc * torch.sinc(2.0 * fc * n)
    win = torch.hamming_window(taps, periodic=False, device=y.device, dtype=y.dtype)
    h = h * win
    h = h / (h.sum() + 1e-8)
    y3 = y.reshape(1, 1, -1)
    y3 = F.pad(y3, (half, half), mode="reflect")
    out = F.conv1d(y3, h.view(1, 1, taps))
    return out.reshape(1, -1)


def _diff_soft_sg_denoise(
    y: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    window: torch.Tensor | None = None,
    prop_decrease: float = 0.85,
    threshold_std: float = 1.5,
) -> torch.Tensor:
    """可微 STFT 软谱门限衰减（训练期 EoT 模拟攻击者 sg_denoise）。"""
    orig_len = y.shape[-1]
    w = window.to(y.device, dtype=y.dtype) if window is not None else torch.hann_window(win_length, device=y.device, dtype=y.dtype)
    Z = torch.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                   window=w, return_complex=True)
    mag = torch.sqrt(Z.real.pow(2) + Z.imag.pow(2) + 1e-12)
    T = mag.shape[-1]
    k_sil = max(1, int(math.ceil(T * 0.15)))
    with torch.no_grad():
        frame_e = mag.pow(2).sum(dim=1)  # [1, T]
        _, sil_idx = torch.topk(frame_e, k=k_sil, dim=-1, largest=False)
    sil_mag = torch.gather(mag, dim=-1, index=sil_idx.unsqueeze(1).expand(-1, mag.shape[1], -1))
    mu = sil_mag.mean(dim=-1, keepdim=True)
    sigma = sil_mag.std(dim=-1, keepdim=True, unbiased=False)
    thresh = mu + float(threshold_std) * sigma
    gate = torch.sigmoid((mag - thresh) / (0.1 * mu + 1e-6))
    gain = (1.0 - prop_decrease) + prop_decrease * gate
    Z_hat = torch.complex(Z.real * gain, Z.imag * gain)
    out = torch.istft(Z_hat, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                      window=w, length=orig_len)
    return out.reshape(1, -1).clamp(-1.0, 1.0)


def differentiable_channel_eot(
    y: torch.Tensor,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    window: torch.Tensor | None = None,
    choice: int | None = None,
) -> torch.Tensor:
    """离线训练用可微信道变换期望（EoT）：T0 恒等 / T1 8k重采样 / T2 随机LPF / T3 软谱门限+增益 / T4 STE量化+微噪。"""
    orig_len = y.shape[-1]
    if choice is None:
        u = random.random()
        if u < 0.25:
            choice = 0
        elif u < 0.50:
            choice = 1
        elif u < 0.70:
            choice = 2
        elif u < 0.85:
            choice = 3
        else:
            choice = 4

    if choice == 0:
        return y

    if choice == 1:
        # T1: 可微 16k -> 8k -> 16k 重采样
        try:
            import torchaudio

            y_lo = torchaudio.functional.resample(y, orig_freq=sr, new_freq=8000)
            y_hi = torchaudio.functional.resample(y_lo, orig_freq=8000, new_freq=sr)
            if y_hi.shape[-1] >= orig_len:
                return y_hi[..., :orig_len].clamp(-1.0, 1.0)
            return F.pad(y_hi, (0, orig_len - y_hi.shape[-1])).clamp(-1.0, 1.0)
        except Exception:
            return _diff_sinc_lowpass(y, sr=sr, cutoff_hz=3850.0).clamp(-1.0, 1.0)

    if choice == 2:
        # T2: 随机截止频率 [3400, 6400] Hz 可微 sinc 低通
        fc = random.uniform(3400.0, 6400.0)
        return _diff_sinc_lowpass(y, sr=sr, cutoff_hz=fc).clamp(-1.0, 1.0)

    if choice == 3:
        # T3: 可微软谱门限衰减 + 幅值随机缩放 [0.7, 1.3]
        y_sg = _diff_soft_sg_denoise(
            y, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window
        )
        scale = random.uniform(0.7, 1.3)
        return (y_sg * scale).clamp(-1.0, 1.0)

    # T4: STE 均匀位深量化 + 微弱高斯码本失真噪声
    bits = random.uniform(6.0, 10.0)
    levels = 2.0 ** (bits - 1.0)
    y_q = y + (torch.round(y * levels) / levels - y).detach()
    sigma = random.uniform(0.002, 0.008)
    y_q = y_q + torch.randn_like(y_q) * sigma
    return y_q.clamp(-1.0, 1.0)


def add_noise_paper_plus(
    enkidu,
    waveform: torch.Tensor,
    d_r: torch.Tensor,
    d_i: torch.Tensor,
    level: float | None = None,
    random_offset: bool = True,
    mask_ratio: float = 0.0,
    use_band_mask: bool = True,
    use_energy_gate: bool = True,
) -> torch.Tensor:
    """Enkidu-Plus 在线叠加：FreqSmooth + 共振峰频带掩码 M(f) + 语音能量包络门控 g(t)（纯 STFT，0 额外神经网络）。"""
    x = waveform.reshape(1, -1).to(enkidu.device)
    stft = torch.stft(
        x,
        n_fft=enkidu.n_fft,
        hop_length=enkidu.hop_length,
        win_length=enkidu.win_length,
        return_complex=True,
        window=enkidu.window,
    )
    frames = stft.shape[-1]
    L = d_r.shape[-1]
    off = random.randint(0, L - 1) if random_offset else 0
    r = tile(freq_smooth(d_r), frames, off)[..., :frames]
    i = tile(freq_smooth(d_i), frames, off)[..., :frames]

    if mask_ratio > 0.0 and frames > 1:
        n_blocks = max(1, (frames + L - 1) // L)
        keep = torch.rand(n_blocks, device=enkidu.device) >= mask_ratio
        if not keep.any():
            keep[random.randint(0, n_blocks - 1)] = True
        bmask = keep.repeat_interleave(L)[:frames].to(r.dtype).view(1, 1, frames)
        r = r * bmask
        i = i * bmask

    fmask = None
    if use_band_mask:
        sr = int(getattr(enkidu, "sample_rate", 16000))
        fmask = formant_band_mask(
            n_fft=enkidu.n_fft, sr=sr, normalize_energy=True,
            device=enkidu.device, dtype=r.dtype,
        )
        r = r * fmask
        i = i * fmask

    if use_energy_gate:
        g = speech_envelope_gate(stft.detach(), band_mask=fmask)
        r = r * g
        i = i * g

    lvl = enkidu.noise_level if level is None else level
    out = torch.complex(stft.real + r * lvl, stft.imag + i * lvl)
    y = torch.istft(
        out,
        n_fft=enkidu.n_fft,
        hop_length=enkidu.hop_length,
        win_length=enkidu.win_length,
        window=enkidu.window,
        length=x.shape[-1],
    )
    return y.reshape(1, -1).clamp(-1.0, 1.0).to(waveform.device)


def train_paper_plus(
    enkidu,
    audios,
    align: str = "paper_plus",
    lambda_perceptual: float = 0.1,
    eps: float | None = None,
    quiet: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """L4 Enkidu-Plus 离线训练（支持 paper_band / paper_band_gate / paper_plus 递进消融）。"""
    from third_party.Enkidu.core.enkidu import Enkidu

    if align not in PLUS_MODES:
        raise ValueError(f"unknown Enkidu-Plus align={align!r}; expected one of {list(PLUS_MODES)}")
    use_band_mask, use_energy_gate, use_eot = PLUS_MODES[align]
    sr = int(getattr(enkidu, "sample_rate", 16000))

    F_bins = enkidu.n_fft // 2 + 1
    L = enkidu.frame_length
    d_r = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    d_i = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    if eps is not None:
        with torch.no_grad():
            d_r.clamp_(-eps, eps)
            d_i.clamp_(-eps, eps)
    # 频带重分配 + 能量门控 + EoT 下有效支撑集缩小且梯度含随机信道方差，适当提高步长防止 40 步欠收敛
    lr_scale = 3.0 if use_eot else (2.5 if use_energy_gate else 2.0)
    wd = min(float(enkidu.decay), 0.05)
    opt = torch.optim.Adam([d_r, d_i], lr=float(enkidu.alpha) * lr_scale, weight_decay=wd)

    audios_dev = [x.reshape(1, -1).to(enkidu.device) for x in audios]
    with torch.no_grad():
        clean_embs = [Enkidu.extract_embedding(x, enkidu.model, enkidu.device).detach() for x in audios_dev]

    n = max(len(audios_dev), 1)
    t0 = time.time()
    history = []

    for step in range(enkidu.steps):
        opt.zero_grad()
        loss_sum = 0.0
        cos_sum = 0.0
        for x, e in zip(audios_dev, clean_embs):
            y = add_noise_paper_plus(
                enkidu,
                x,
                d_r,
                d_i,
                random_offset=True,
                mask_ratio=getattr(enkidu, "mask_ratio", 0.3),
                use_band_mask=use_band_mask,
                use_energy_gate=use_energy_gate,
            )
            if use_eot:
                y_eval = differentiable_channel_eot(
                    y,
                    sr=sr,
                    n_fft=enkidu.n_fft,
                    hop_length=enkidu.hop_length,
                    win_length=enkidu.win_length,
                    window=enkidu.window,
                )
            else:
                y_eval = y
            eh = Enkidu.extract_embedding(y_eval, enkidu.model, enkidu.device)
            lfea = 1.0 - F.mse_loss(e, eh)
            lper = Enkidu.perceptual_loss(x, y)
            loss_i = lfea + lambda_perceptual * lper
            loss_i.backward()
            loss_sum += float(loss_i.detach().item())
            cos_sum += float(F.cosine_similarity(e, eh.detach()).mean().item())
        opt.step()
        if eps is not None:
            with torch.no_grad():
                d_r.clamp_(-eps, eps)
                d_i.clamp_(-eps, eps)
        mean_loss = loss_sum / n
        mean_cos = cos_sum / n
        history.append({"step": step + 1, "loss": round(mean_loss, 4), "cos_sim": round(mean_cos, 4)})
        if not quiet and ((step + 1) % 5 == 0 or step == 0 or step + 1 == enkidu.steps):
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (enkidu.steps - step - 1)
            print(f"[{align}] step {step + 1}/{enkidu.steps} loss={mean_loss:.4f} "
                  f"cos={mean_cos:.4f} elapsed={elapsed:.1f}s eta={eta:.0f}s", flush=True)

    meta = {
        "align": align,
        "use_band_mask": use_band_mask,
        "use_energy_gate": use_energy_gate,
        "use_eot": use_eot,
        "band_hz": [200, 300, 3600, 3900] if use_band_mask else None,
        "g_min": 0.03 if use_energy_gate else None,
        "init": "normal(0,1)",
        "loss": "E_T[1 - mse(e, E(T(y)))] + lambda*lper" if use_eot else "1 - mse(e, eh) + lambda*lper",
        "smoother": "freq_smooth(k=5)",
        "tiling": "full-frame mod",
        "temporal_aug": True,
        "mask_ratio_train": getattr(enkidu, "mask_ratio", 0.3),
        "eps": eps,
        "final_loss": history[-1]["loss"] if history else None,
        "final_train_cos": history[-1]["cos_sim"] if history else None,
        "delta_absmax": round(float(max(d_r.abs().max(), d_i.abs().max())), 4),
    }
    return d_r.detach(), d_i.detach(), meta
