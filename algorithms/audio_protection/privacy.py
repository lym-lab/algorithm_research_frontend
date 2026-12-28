"""ECAPA-TDNN 特征与 PORCUPINE。只输出量化索引，不对波形进行重合成。"""
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from scipy.stats import binom

WEIGHTS = Path(__file__).resolve().parent / "weights"


@lru_cache(maxsize=1)
def extractor(device):
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

    mel = Fbank(n_mels=80).to(device).eval()
    model = ECAPA_TDNN(input_size=80, channels=[1024] * 4 + [3072],
                       kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                       attention_channels=128, lin_neurons=192)
    state = torch.load(WEIGHTS / "embedding_model.ckpt", weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return mel, model.to(device).eval()


@torch.inference_mode()
def embeddings(audio, device):
    """等长的 16 kHz 单声道语音 (批次, 采样点)。使用句内去均值、不除标准差。"""
    # SpeechBrain 首次导入会启用 TF32。限定在声纹提取内，保持本组校准的
    # 数值设置。HTTP 两种入口共用同一把推理锁，避免水印与此处交错运行。
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    previous = (matmul.allow_tf32, cudnn.allow_tf32)
    try:
        mel, model = extractor(device)
        if torch.device(device).type == "cuda":
            matmul.allow_tf32 = True
            cudnn.allow_tf32 = True
        f = mel(audio.to(device))
        x = model(f - f.mean(1, keepdim=True)).squeeze(1)
        return x.cpu().numpy()
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous


def get_book(family, depth, run=1):
    return np.load(WEIGHTS / ("codebooks_" + family) / f"codebook_{depth}bit_r{run}.npy",
                   allow_pickle=False)


def nearest(x, codebook):
    """公式 (1)，码字编号从 0 起。分批避免构造 N×K×192 的常驻副本。"""
    return np.concatenate([((v[:, None] - codebook) ** 2).sum(2).argmin(1)
                           for v in np.array_split(x, max(1, (len(x)+255)//256))])


def project(x, book):
    """公式 (2)–(3)，用相邻两线段投影误差确定段号，返回连续曲线坐标。"""
    i = np.clip(nearest(x, book), 1, len(book)-2)

    def fit(j):
        start = book[j]
        vec = book[j+1] - start
        den = np.maximum((vec*vec).sum(1), 1e-12)
        t = np.clip(((x-start)*vec).sum(1) / den, 0, 1)
        y = start + t[:, None] * vec
        return ((y-x)**2).sum(1), j + t, y

    a, ul, yl = fit(i-1)
    b, ur, yr = fit(i)
    right = b < a
    return np.where(right, ur, ul), np.where(right[:, None], yr, yl)


def normalize_occurrence(reference, curve):
    """按论文第 4 节沿曲线方向等频分块。校准集可整除 K，无截断余数。"""
    k = len(curve)
    if len(reference) < k or len(reference) % k:
        raise ValueError("校准集大小须为码字数的正整数倍")
    u, y = project(reference, curve)
    order = np.argsort(u, kind="stable")
    means = y[order].reshape(k, -1, y.shape[-1]).mean(1)
    # 附加实验保留两个相邻分组间的阈值，未使用测试集选择边界。
    z = u[order].reshape(k, -1)
    boundaries = (z[:-1, -1] + z[1:, 0]) / 2
    return means, boundaries


def metrics(counts):
    """D_KL 是“各箱计数的分布”相对二项分布，不是码字概率对均匀分布。"""
    n, k = int(sum(counts)), len(counts)
    p = counts[counts > 0] / n
    occ, freq = np.unique(counts, return_counts=True)
    h = freq / k
    kl = h @ (np.log2(h) - binom.logpmf(occ, n, 1/k) / np.log(2))
    return dict(kl_bits=float(kl), entropy_bits=float(-p @ np.log2(p)),
                worst_bits=float(-np.log2(counts.min()/n)) if counts.min() else None,
                empty=int((counts == 0).sum()), std=float(np.std(counts)),
                sparsity=float(np.linalg.norm(counts)/n))


def encode_private(waveform, device, depth):
    """每条上传语音作为一个说话人观察值。评估图使用固定留出集。"""
    x = embeddings(waveform.reshape(1, -1), device)
    vq = get_book("vq", depth)
    with np.load(WEIGHTS / "calibration.npz", allow_pickle=False) as cal:
        k = int(nearest(x, cal[f"book_{depth}"])[0])
        conventional = int(nearest(x, vq)[0])
        a, b = [cal[f"{name}_{depth}"].tolist() for name in ("vq", "normalized")]
    return k, conventional, a, b
