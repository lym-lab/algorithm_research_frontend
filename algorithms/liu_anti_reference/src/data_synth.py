"""演示用合成人脸样图片数据集（CPU 演示）。

论文用 LAION 60 万 + Celeb-A 20 万 + TikTok 3 万张图训练 ANE。
演示环境无法承载，改为程序合成的"类人脸"图片：肤色渐变背景 +
眼睛/嘴部色块 + 噪纹理，多张不同身份（不同底色/五官位置）。
真实复现时可直接把 dataset 换成 CelebA-HQ 等人脸数据。
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def synth_face(size, hue, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack([
        0.72 + 0.12 * hue + 0.06 * np.sin(yy / 10.0),
        0.58 + 0.08 * hue + 0.05 * np.cos(xx / 12.0),
        0.52 + 0.04 * np.sin((xx + yy) / 14.0),
    ], axis=-1)
    img += 0.02 * rng.standard_normal((size, size, 3))
    # 眼睛
    for cx in (int(size * 0.35), int(size * 0.65)):
        cy = int(size * 0.42)
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= (size * 0.05) ** 2
        img[mask] = [0.15, 0.12, 0.14]
    # 嘴
    cy, cx = int(size * 0.68), size // 2
    mask = ((yy - cy) / (size * 0.05)) ** 2 + \
           ((xx - cx) / (size * 0.14)) ** 2 <= 1.0
    img[mask] = [0.30, 0.10, 0.12]
    return np.clip(img, 0, 1).astype(np.float32)


class SyntheticFaceDataset(Dataset):
    def __init__(self, n=32, size=128, seed=0):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        hue = (idx % 6) / 6.0
        img = synth_face(self.size, hue, self.seed * 1000 + idx)
        return torch.from_numpy(img).permute(2, 0, 1)
