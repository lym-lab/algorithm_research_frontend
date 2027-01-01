"""可微数据增强（论文 §4.1 / §4.2 鲁棒性设计）。

训练与攻击优化时对 I_adv 施加常见变换，保证噪声经过真实传播链路
（压缩、裁剪、缩放、加噪、调色）后仍有效。全部为可微操作，
梯度可回传到噪声上。
"""

import torch
import torch.nn.functional as F


def diff_jpeg(x, quality=80):
    """JPEG 近似可微替代：量化 DCT 系数前太复杂，常用做法是以
    加性噪声+轻微模糊近似压缩失真（AdvProp 系列常用）。"""
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]],
                     device=x.device) / 16.0
    k = k.view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    blurred = F.conv2d(x, k, padding=1, groups=x.shape[1])
    # 质量越低噪声越大、模糊越强
    noise_amp = (100 - quality) / 100 * 0.03
    return blurred + noise_amp * torch.randn_like(x)


def diff_crop_resize(x, scale_range=(0.75, 1.0)):
    """随机中心裁剪后双线性缩放回原尺寸（可微）。"""
    B, C, H, W = x.shape
    scale = torch.empty(B, device=x.device).uniform_(*scale_range)
    out = []
    for b in range(B):
        s = scale[b].item()
        h2, w2 = int(H * s), int(W * s)
        y0, x0 = (H - h2) // 2, (W - w2) // 2
        crop = x[b:b + 1, :, y0:y0 + h2, x0:x0 + w2]
        out.append(F.interpolate(crop, size=(H, W), mode="bilinear",
                                 align_corners=False))
    return torch.cat(out)


def diff_gaussian_noise(x, std=0.02):
    return x + std * torch.randn_like(x)


def diff_color_jitter(x, brightness=0.1, contrast=0.1):
    """亮度/对比度抖动（可微）。"""
    b = 1 + torch.empty(x.shape[0], 1, 1, 1, device=x.device)\
        .uniform_(-brightness, brightness)
    c = 1 + torch.empty(x.shape[0], 1, 1, 1, device=x.device)\
        .uniform_(-contrast, contrast)
    mean = x.mean(dim=(2, 3), keepdim=True)
    return (x - mean) * c + mean + (b - 1)


def random_augment(x, jpeg=True, crop=True, noise=True, color=True):
    """随机组合若干变换（训练/优化期鲁棒性增强）。"""
    if crop and torch.rand(1) < 0.5:
        x = diff_crop_resize(x)
    if jpeg and torch.rand(1) < 0.5:
        x = diff_jpeg(x, quality=int(torch.randint(60, 95, (1,))))
    if noise and torch.rand(1) < 0.3:
        x = diff_gaussian_noise(x)
    if color and torch.rand(1) < 0.5:
        x = diff_color_jitter(x)
    return x.clamp(0, 1)


def harsh_augment(x):
    """社交平台强压缩链（加分项改进方案用）。

    在原 random_augment 基础上，以更高概率施加接近微信二次压缩强度的
    变换：低质量 JPEG（q≈30-60）+ 先缩小再放大的分辨率抖动，且可能
    连续施加两次模拟多次转发。全部可微，梯度可回传到噪声。
    """
    x = random_augment(x)
    if torch.rand(1) < 0.7:
        scale = 0.7 + 0.2 * torch.rand(1).item()
        h, w = x.shape[2:]
        small = F.interpolate(x, size=(int(h * scale), int(w * scale)),
                              mode="bilinear", align_corners=False)
        x = F.interpolate(small, size=(h, w), mode="bilinear",
                          align_corners=False)
        q = int(torch.randint(30, 61, (1,)))
        x = diff_jpeg(x, quality=q)
        if torch.rand(1) < 0.4:  # 模拟转发再压缩
            x = diff_jpeg(x, quality=q)
    return x.clamp(0, 1)
