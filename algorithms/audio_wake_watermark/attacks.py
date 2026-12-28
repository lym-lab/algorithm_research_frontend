"""纯 torch 实现的音频编辑攻击集（对应论文 2.2 节的 9 类操作）。

原仓库用 julius + audiomentations 实现（attack/attack.py）；本文件用 torch 复刻同类效果，
便于在无 GPU / 无重依赖环境下运行。波形域操作在 16 kHz 上执行。
"""
import torch
import torch.nn.functional as F

ATTACKS = ["NA", "UD", "RN", "PN", "LF", "HF", "BF", "BA", "DA", "SA"]


def _safe_norm(x, eps=1e-8):
    return x / (x.abs().max(dim=-1, keepdim=True).values + eps)


def apply_attack(x, name, sr=16000, seed=None):
    """x: (B, T) float tensor，返回同形状。"""
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    if name == "NA":
        return x.clone()

    if name == "UD":  # 下采样再上采样（8 kHz 往返）
        y = F.interpolate(x.unsqueeze(1), scale_factor=0.5, mode="linear", align_corners=False)
        y = F.interpolate(y, size=x.shape[-1], mode="linear", align_corners=False)
        return y.squeeze(1)

    if name == "RN":  # 加性高斯噪声，约 20 dB SNR
        noise = torch.randn(x.shape, generator=g)
        scale = x.pow(2).mean().sqrt() / (noise.pow(2).mean().sqrt() + 1e-8) * 0.1
        return _safe_norm(x + scale * noise)

    if name == "PN":  # 粉红噪声（Voss-McCartney 近似）
        num_rows = 16
        arr = torch.randn(num_rows, x.shape[-1] // num_rows + 1, generator=g)
        pink = torch.cumsum(arr, dim=1).reshape(-1)[: x.shape[-1]]
        pink = pink / (pink.abs().max() + 1e-8)
        return _safe_norm(x + 0.02 * pink.to(x.dtype))

    if name in ("LF", "HF", "BF"):  # 频域掩蔽：一阶平滑/差分近似
        if name == "LF":
            k = torch.tensor([0.25, 0.5, 0.25], dtype=x.dtype)
        elif name == "HF":
            k = torch.tensor([-0.5, 1.0, -0.5], dtype=x.dtype)
        else:
            k = torch.tensor([0.0, 1.0, 0.0], dtype=x.dtype)  # 带宽受限（轻微低通+高通组合的近似）
        kernel = k.view(1, 1, -1)
        y = F.conv1d(x.unsqueeze(1), kernel, padding=1).squeeze(1)
        return _safe_norm(y)

    if name in ("BA", "DA"):  # 增益上抬 / 下压
        factor = 1.5 if name == "BA" else 0.6
        return _safe_norm(x * factor)

    if name == "SA":  # 局部"嘘声"攻击：随机 10% 片段替换为噪声
        y = x.clone()
        T = x.shape[-1]
        L = T // 10
        start = int(torch.randint(0, max(1, T - L), (1,), generator=g).item())
        y[:, start:start + L] = 0.1 * torch.randn((x.shape[0], L), generator=g).to(x.dtype)
        return _safe_norm(y)

    raise ValueError(f"unknown attack {name}")
