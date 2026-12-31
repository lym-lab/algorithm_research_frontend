# -*- coding: utf-8 -*-
"""推理链路：源语音 -> B6 BN VQ 前 256 维 + 目标说话人 one-hot -> F0 回归器预测 -> 目标说话人 + SA HiFi-GAN 重合成。

  源语音
   ├─ SA-toolkit B6 ASR-BN（bn_tdnnf_600h_vq_64）VQ 量化前 256 维瓶颈
   │    -> F0 回归器 + 目标说话人 one-hot(247) -> 每帧 F0 + 清浊音
   │    └─ 后处理：去毛刺/补短缝/中值平滑，改善合成语音清晰度
   ├─ 匿名目标说话人：默认按 seed 从 SA HiFi-GAN 的 247 人池中随机选；样例可指定 target_idx
   ├─ ECAPA 192 维：仅用于报告“源 vs 匿名”说话人余弦相似度
   └─ SA HiFi-GAN：预测 F0 + ASR-BN（同一 B6 TDNN-F 提取器，经 VQ）+ 目标说话人 one-hot -> 匿名化波形

  说明：F0 回归器与声码器共用同一份说话人表示（247 人 one-hot，即 LibriTTS train-clean-100
  的 247 位说话人 / SA-toolkit 说话人池顺序），预测出的 F0 与声码器合成音色一致。
  F0 回归器输入的 BN 特征按训练时的逐维全局均值/标准差标准化（存在权重文件 norm 字段）。
"""
import os

import numpy as np
import torch

from .config import F0_CKPT, F0_MIN, F0_MAX
from .features import read_wav, extract_f0_parselmouth, extract_f0_yaapt, ECAPAVerifier, PreVQBNExtractor, smooth_f0
from .model import FrameF0, predict_f0
from .vocoder import synth as hifigan_synth, pool_size, pool_speakers, load_hifigan

_ENGINE = {}


def get_engine(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in _ENGINE:
        ck = torch.load(F0_CKPT, map_location=device, weights_only=False)
        m = FrameF0(spk_dim=247, bn_dim=256).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        hg = load_hifigan(device)
        to_t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)
        _ENGINE[device] = {
            "f0": m,
            "val": ck.get("val", {}),
            "bn": PreVQBNExtractor(device, hg.bn_extractor),
            "bn_mean": to_t(ck["norm"]["mu"]),
            "bn_std": to_t(ck["norm"]["std"]),
            "ver": ECAPAVerifier(device),
        }
    return _ENGINE[device]


@torch.no_grad()
def anonymize(w, eng, dev, seed=42, strength=1.0, target_idx=None):
    """w: 16 kHz float32 单声道波形（建议 0.5–180 s）。

    target_idx: 指定 247 人池中的目标说话人下标；None 时按 seed 随机选。
    返回 (匿名波形, 报告 dict)。
    """
    f0_orig = extract_f0_parselmouth(w)          # 10 ms 帧
    T = len(f0_orig)
    # 1) BN：B6 提取器 VQ 前特征（~20 ms/帧），按训练约定最近邻对齐到 10 ms 并标准化
    bn = eng["bn"](w)
    grid_t = (np.arange(T) + 0.5) * 0.01
    t = (np.arange(bn.shape[0]) + 0.5) * 0.02
    j = np.clip(np.searchsorted(t, grid_t), 0, len(t) - 1)
    bn_t = (torch.from_numpy(bn[j].astype(np.float32)).to(dev) - eng["bn_mean"]) / eng["bn_std"]
    bn_t = bn_t[None]
    # 2) 匿名目标说话人：247 人池按 seed 随机选，或由样例指定 target_idx
    n_pool = pool_size(dev)
    if target_idx is None:
        spk_idx = int(np.random.default_rng(seed).integers(0, n_pool))
    else:
        spk_idx = int(target_idx) % n_pool
    spk_name = pool_speakers(dev)[spk_idx]
    # 3) F0 回归器：说话人条件 = 目标说话人 one-hot（与声码器同一身份空间）
    oh = torch.zeros(1, n_pool, dtype=torch.float32, device=dev)
    oh[0, spk_idx] = 1.0
    f0_pred, _ = predict_f0(eng["f0"], bn_t, oh)
    f0_pred = f0_pred[0].cpu().numpy()
    f0_pred = np.where(f0_pred > 0, np.clip(f0_pred, F0_MIN, F0_MAX), 0.0)
    # 3b) 去短孤岛 / 补短缝 / 中值平滑，抑制逐帧毛刺
    f0_pred = smooth_f0(f0_pred)
    # 4) strength < 1 时把预测 F0 往原始 F0 混合（log-F0 域）
    if strength < 1.0:
        mask = (f0_pred > 0) & (f0_orig > 0)
        f0_use = np.where(
            mask,
            np.exp(strength * np.log(np.maximum(f0_pred, 1.0))
                   + (1 - strength) * np.log(np.maximum(f0_orig, 1.0))),
            f0_pred,
        )
    else:
        f0_use = f0_pred
    # 5) SA HiFi-GAN 重合成
    audio, _ = hifigan_synth(f0_use, w, speaker_idx=spk_idx, device=dev)
    # 输出 F0 用 YAAPT 度量（失败则退回 ParSelmouth）
    try:
        f0_anon = extract_f0_yaapt(audio)
    except Exception:
        f0_anon = extract_f0_parselmouth(audio)
    Tn = min(len(f0_anon), T)
    med = lambda a: float(np.median(a[a > 0])) if (a > 0).any() else 0.0
    report = {
        "duration_src_s": round(len(w) / 16000, 2),
        "duration_out_s": round(len(audio) / 16000, 2),
        "n_frames": int(T),
        "f0_src_median_hz": round(med(f0_orig), 1),
        "f0_anon_median_hz": round(med(f0_anon), 1),
        "f0_regressor_pred_median_hz": round(med(f0_pred), 1),
        "voiced_ratio_src": round(float((f0_orig > 0).mean()), 3),
        "voiced_ratio_anon": round(float((f0_anon > 0).mean()), 3),
        "voiced_ratio_regressor_pred": round(float((f0_pred > 0).mean()), 3),
        "voiced_acc_pct": round(float(((f0_orig[:Tn] > 0) == (f0_anon[:Tn] > 0)).mean() * 100) if Tn else 0.0, 2),
        "speaker_pool_index": spk_idx,
        "speaker_pool_name": spk_name,
        "speaker_pool_size": n_pool,
    }
    e_src, e_anon = eng["ver"](w), eng["ver"](audio)
    report["speaker_cos_src_anon"] = round(
        float(np.dot(e_src, e_anon) / (np.linalg.norm(e_src) * np.linalg.norm(e_anon) + 1e-8)), 4)
    report["parameters"] = {"seed": int(seed), "pitch_strength": float(strength),
                            "target_idx": int(spk_idx)}
    return audio, report
