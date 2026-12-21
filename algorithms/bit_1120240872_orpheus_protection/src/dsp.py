"""可微 DSP 工具:chroma 音调表示与 Bark 心理声学掩蔽阈值(论文 §4.3, Eq.10/12)。

librosa 不可微,这里全部用 torch 实现;Θ(x) 与 chroma(x) 按算法 1 作为常量缓存。
"""
import math
import torch

# 常量:C0 = 16.35 Hz( MIDI 0 ),pitch(f) = 12*log2(f/C0)
_C0 = 440.0 * 2 ** (-57 / 12)


def stft_mag(x: torch.Tensor, n_fft: int = 2048, hop: int = 512) -> torch.Tensor:
    """幅度谱 (B, F, T),可微。"""
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, window=torch.hann_window(
        n_fft, device=x.device), return_complex=True, center=True)
    return spec.abs()


def _circ_dist(a: torch.Tensor, b: float) -> torch.Tensor:
    """12 音级圆上的最短距离。"""
    d = (a - b).abs() % 12.0
    return torch.minimum(d, 12.0 - d)


def diff_chroma(x: torch.Tensor, sr: int = 44100, n_fft: int = 2048,
                hop: int = 512) -> torch.Tensor:
    """可微 chroma:输出 (B, 12),每个 pitch class 的能量。

    Eq.(10) 中的 c(x) ∈ R^12。频 bin 按连续音高做圆上线性插值分配到 12 类。
    """
    mag = stft_mag(x, n_fft, hop)                      # (B, F, T)
    energy = mag.sum(dim=2)                            # (B, F) 每 bin 能量
    freqs = torch.linspace(0, sr / 2, energy.shape[1], device=x.device)
    pitch = 12 * torch.log2(freqs.clamp(min=_C0) / _C0)  # 连续音高
    pc = pitch % 12.0                                  # (F,) 圆上位置
    # 圆线性插值权重 (F, 12):邻近的整数音级拿权重,跨 0/11 边界同样处理
    w = torch.zeros(freqs.shape[0], 12, device=x.device)
    for k in range(12):
        d = _circ_dist(pc, float(k))                   # (F,)
        w[:, k] = (1.0 - d).clamp(min=0)
    chroma = energy @ w                                # (B, 12)
    return chroma


def tonal_projection(chroma: torch.Tensor, T: torch.Tensor | None = None) -> torch.Tensor:
    """Eq.(10): z(x) = T · c(x)/||c(x)||_1。T 缺省为单位阵。"""
    c = chroma / chroma.abs().sum(dim=1, keepdim=True).clamp(min=1e-8)
    if T is None:
        return c
    return c @ T.T


def harmonic_alignment_loss(z_x: torch.Tensor, z_delta: torch.Tensor) -> torch.Tensor:
    """Eq.(11): L_HAR = || z(x) - z(δ) ||_2(谱一致,扰动藏进和声框架)。"""
    return torch.norm(z_x.detach() - z_delta, p=2, dim=-1).mean()


def hz_to_bark(f: torch.Tensor) -> torch.Tensor:
    """Zwicker Bark 换算。"""
    return 13.0 * torch.atan(0.00076 * f) + 3.5 * torch.atan((f / 7500.0) ** 2)


def bark_masking_threshold(x: torch.Tensor, sr: int = 44100, n_fft: int = 2048,
                           hop: int = 512, n_bands: int = 24,
                           alpha: float = 0.03) -> torch.Tensor:
    """简化心理声学模型:返回每 (bin,t) 的掩蔽阈值 Θ(x),形状同幅度谱 (B,F,T)。

    步骤:能量按 Bark 带聚合 → 带内阈值 ≈ alpha*E_band(自身掩蔽近似)+ 扩展
    → 加绝对听阈 → 插值回频率 bin。输入建议 no grad 调用并缓存(算法 1 第 2 行)。
    """
    with torch.no_grad():
        mag = stft_mag(x, n_fft, hop)                             # (B,F,T)
        power = mag ** 2
        freqs = torch.linspace(0, sr / 2, power.shape[1], device=x.device)
        bark = hz_to_bark(freqs)
        edges = torch.linspace(0, bark.max().item(), n_bands + 1, device=x.device)
        # 每 bin 归属的带索引
        idx_f = torch.clamp((bark - edges[0]) / (edges[1] - edges[0]), 0, n_bands - 1)
        band_power = torch.zeros(power.shape[0], n_bands, power.shape[2],
                                 device=x.device)
        for b in range(n_bands):
            m = ((idx_f >= b) & (idx_f < b + 1)).float()
            band_power[:, b] = (power * m.unsqueeze(0).unsqueeze(-1)).sum(dim=1)
        # 带阈值:alpha*E(自身掩蔽近似)+ 绝对听阈(Johnston 近似)
        band_thr = alpha * band_power.clamp(min=1e-12)
        band_of_bin = idx_f.long()                                   # (F,)
        abs_thr_hz = (3.64 * (freqs.clamp(min=20) / 1000.0) ** -0.8
                      - 6.5 * torch.exp(-0.6 * (freqs.clamp(min=20) / 1000.0 - 3.3) ** 2)
                      + 1e-3 * (freqs.clamp(min=20) / 1000.0) ** 4).clamp(min=1e-12)
        thr_per_bin = band_thr[:, band_of_bin, :] + abs_thr_hz.unsqueeze(0).unsqueeze(-1)
        return thr_per_bin.clamp(min=1e-12)


def psychoacoustic_loss(x_stft: torch.Tensor, x_adv: torch.Tensor,
                        theta: torch.Tensor, n_fft: int = 2048, hop: int = 512) -> torch.Tensor:
    """Eq.(12): L_PSY = E[ ((STFT(x) - STFT(x_adv)) / Θ(x))^2 ],按时频 bin 取期望。"""
    adv_mag = stft_mag(x_adv, n_fft, hop)
    return (((x_stft.detach() - adv_mag) / theta) ** 2).mean()
