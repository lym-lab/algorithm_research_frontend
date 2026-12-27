#!/usr/bin/env python
"""说话人嵌入余弦相似度验证脚本（alpha 梯度实验的客观证据）。

用仓库自带的 CAMPPlus 说话人编码器（campplus_cn_common.bin，ECAPA 变体），
对 源音频 / 参考音频 / 五档匿名输出 提取 192 维说话人嵌入，计算余弦相似度，
证明 alpha 越低 -> 匿名输出越不像源说话人，也不像参考说话人（匿名化越强）。

用法（在仓库根目录运行）:
  python metrics_spk_sim.py
"""
import os
import glob
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"
SRC = "test_waves/azuma_0.wav"
REF = "test_waves/trump_0.wav"
ANON_DIR = "experiments/alpha_gradient"


def load_encoder(device="cuda"):
    cfg = OmegaConf.load(CFG)
    enc = hydra.utils.instantiate(cfg).to(device).eval()
    enc.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    for p in enc.parameters():
        p.requires_grad = False
    return enc


@torch.no_grad()
def extract(enc, wav_path, device="cuda"):
    wav, _ = librosa.load(wav_path, sr=16000)
    t = torch.from_numpy(wav).unsqueeze(0).float().to(device)  # (1, T)
    feat = kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat_lens = torch.tensor([feat.size(0)], dtype=torch.int32).to(device) // 2
    feat = feat.unsqueeze(0)  # (1, T, 80)
    emb = enc(feat, feat_lens)  # (1, 192)
    emb = F.normalize(emb, dim=-1)
    return emb.squeeze(0).cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")
    enc = load_encoder(device)

    emb_src = extract(enc, SRC, device)
    emb_ref = extract(enc, REF, device)
    print(f"src-ref baseline cos = {cos(emb_src, emb_ref):.4f}  (源/参考是不同说话人，应偏低)")

    alphas = ["1.0", "0.9", "0.8", "0.7", "0.6"]
    rows = []
    for a in alphas:
        p = os.path.join(ANON_DIR, f"alpha_{a}", "azuma_0_trump_0.wav")
        if not os.path.exists(p):
            print(f"[warn] missing {p}")
            continue
        emb = extract(enc, p, device)
        s2a = cos(emb_src, emb)   # 源-匿名
        r2a = cos(emb_ref, emb)   # 参考-匿名
        rows.append((a, s2a, r2a))
        print(f"alpha={a:<4}  SECS(src,anon)={s2a:+.4f}  SECS(ref,anon)={r2a:+.4f}")

    # 写 CSV
    out = "metrics_spk_sim.csv"
    with open(out, "w") as f:
        f.write("alpha,SECS_source_anon,SECS_ref_anon\n")
        for a, s2a, r2a in rows:
            f.write(f"{a},{s2a:.6f},{r2a:.6f}\n")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
