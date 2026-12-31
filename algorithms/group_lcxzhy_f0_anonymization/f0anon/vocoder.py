# -*- coding: utf-8 -*-
"""SA-toolkit HiFi-GAN 声码器封装：预测 F0 + ASR-BN（SA 提取器）+ 目标说话人 one-hot -> 波形。"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .config import SA_PKG_ROOT, HIFIGAN_CKPT

_HG = {}


def load_hifigan(device="cpu"):
    if device in _HG:
        return _HG[device]
    if SA_PKG_ROOT not in sys.path:
        sys.path.insert(0, SA_PKG_ROOT)
    import satools.infer_helper as ih
    m = ih.load_model(HIFIGAN_CKPT)
    m = m.to(device)
    m.eval()
    _HG[device] = m
    return m


@torch.no_grad()
def synth(f0_10ms, wav, speaker_idx=0, device="cpu"):
    """f0_10ms: (T,) Hz，0=清音；wav: 源语音 float32 16k（只用于抽 ASR-BN）；speaker_idx: 0..246。

    返回 (波形 float32 16k, 16000)。
    """
    m = load_hifigan(device)
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(device)
    bn = m.bn_extractor.extract_bn(x).permute(0, 2, 1)   # (1, 256, T_bn)，20 ms 帧
    T_bn = bn.shape[-1]
    f0 = np.asarray(f0_10ms, dtype=np.float32)
    # 10 ms -> 20 ms：两帧取平均（保浊音），长度对齐 BN
    if len(f0) >= 2 * T_bn:
        f0_20 = f0[: 2 * T_bn].reshape(-1, 2).mean(axis=1)
    else:
        f0_20 = np.pad(f0, (0, 2 * T_bn - len(f0))).reshape(-1, 2).mean(axis=1)
    f0_t = torch.from_numpy(f0_20.astype(np.float32))[None].to(device)
    spk = F.one_hot(torch.tensor([int(speaker_idx)], device=device), num_classes=len(m.spk)).float()
    y = m._forward(f0_t, bn, spk)[0, 0].cpu().numpy().astype(np.float32)
    return y, 16000


def pool_size(device="cpu"):
    return len(load_hifigan(device).spk)


def pool_speakers(device="cpu"):
    return list(load_hifigan(device).spk)
