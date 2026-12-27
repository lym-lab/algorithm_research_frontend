#!/usr/bin/env python
"""核心任务四 · Step 3+4：批量 SECS 与 EER 计算。

复用 CAMPPlus 编码器，一次加载、一次提取所有嵌入：
- SECS：源-匿名、参考-匿名 的余弦相似度 -> metrics_secs.csv
- EER：用匿名音频嵌入构造 same/diff trial，扫描阈值求 EER -> metrics_eer.csv

用法（仓库根目录）:
  python metrics_eval.py
"""
import csv
import os
from collections import defaultdict
from itertools import combinations

import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"
REF = "test_waves/trump_0.wav"
ALPHAS = ["0.8", "0.6"]
TEST_CSV = "experiments/metrics/test_set.csv"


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
    t = torch.from_numpy(wav).unsqueeze(0).float().to(device)
    feat = kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat_lens = torch.tensor([feat.size(0)], dtype=torch.int32).to(device) // 2
    emb = enc(feat.unsqueeze(0), feat_lens)
    return F.normalize(emb, dim=-1).squeeze(0).cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b))


def compute_eer(same_scores, diff_scores):
    """扫描阈值，返回 (EER, threshold)。"""
    candidates = sorted(set(same_scores + diff_scores))
    best_eer, best_thr = 1.0, 0.0
    n_same, n_diff = len(same_scores), len(diff_scores)
    for t in candidates:
        far = sum(1 for s in diff_scores if s >= t) / n_diff
        frr = sum(1 for s in same_scores if s < t) / n_same
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer, best_thr = eer, t
    return best_eer, best_thr


def main():
    enc = load_encoder()
    rows = list(csv.reader(open(TEST_CSV)))[1:]  # (utt, spk, src)

    emb_ref = extract(enc, REF)
    src_embs = {}
    anon_embs = {}
    for utt, spk, src in rows:
        src_embs[utt] = extract(enc, src)
        for a in ALPHAS:
            p = f"experiments/metrics/anonymous_audio/alpha_{a}/{utt}/{utt}_trump_0.wav"
            anon_embs[(utt, a)] = extract(enc, p)

    # ---- Step 3: SECS ----
    os.makedirs("experiments/metrics", exist_ok=True)
    with open("experiments/metrics/metrics_secs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "speaker_id", "alpha", "secs_src_anon", "secs_ref_anon"])
        for utt, spk, src in rows:
            for a in ALPHAS:
                s_src = cos(src_embs[utt], anon_embs[(utt, a)])
                s_ref = cos(emb_ref, anon_embs[(utt, a)])
                w.writerow([utt, spk, a, f"{s_src:.6f}", f"{s_ref:.6f}"])

    # ---- Step 4: EER ----
    by_spk = defaultdict(list)
    for utt, spk, src in rows:
        by_spk[spk].append(utt)

    with open("experiments/metrics/metrics_eer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "n_same", "n_diff", "EER", "threshold"])
        for a in ALPHAS:
            same_scores, diff_scores = [], []
            for spk, utts in by_spk.items():
                for u1, u2 in combinations(utts, 2):
                    same_scores.append(cos(anon_embs[(u1, a)], anon_embs[(u2, a)]))
            for spk1, spk2 in combinations(by_spk.keys(), 2):
                for u1 in by_spk[spk1]:
                    for u2 in by_spk[spk2]:
                        diff_scores.append(cos(anon_embs[(u1, a)], anon_embs[(u2, a)]))
            eer, thr = compute_eer(same_scores, diff_scores)
            w.writerow([a, len(same_scores), len(diff_scores), f"{eer:.4f}", f"{thr:.4f}"])
            print(f"alpha={a}  n_same={len(same_scores)} n_diff={len(diff_scores)} "
                  f"EER={eer:.4f} thr={thr:.4f}")
            print(f"  same_score mean={np.mean(same_scores):.4f}  "
                  f"diff_score mean={np.mean(diff_scores):.4f}")

    print("[saved] metrics_secs.csv, metrics_eer.csv")


if __name__ == "__main__":
    main()
