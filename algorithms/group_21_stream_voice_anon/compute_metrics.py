#!/usr/bin/env python
"""核心任务四 · 统一指标计算入口（compute_metrics.py）。

一次性完成全部隐私 + 效用指标：
1. SECS（CAMPPlus 说话人嵌入余弦相似度）
2. EER（匿名音频嵌入构造 same/diff trial，扫描阈值）
3. WER（Whisper base 转写，reference 用 LibriSpeech 官方人工转写）
4. join 输出 combined_privacy_utility.csv

改进：WER 的 reference 改为 LibriSpeech 官方人工转写（official_transcripts.csv），
不再使用“Whisper 转写源音频”；同时保存逐句明细与源音频基线 WER；
计算前统一归一化（小写/去标点/压缩空白）。

输出（experiments/metrics/）：
  metrics_secs.csv / metrics_eer.csv / metrics_wer.csv
  metrics_wer_detail.csv / metrics_wer_baseline.csv / combined_privacy_utility.csv

用法（仓库根目录，需 CAMPPlus 权重 + whisper base 模型）:
  python compute_metrics.py
"""
import csv
import os
import re
from collections import defaultdict
from itertools import combinations

import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf
import whisper
import jiwer

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"
REF = "test_waves/trump_0.wav"
ALPHAS = ["0.8", "0.6"]
TEST_CSV = "experiments/metrics/test_set.csv"
TRANS_CSV = "experiments/metrics/official_transcripts.csv"
OUT_DIR = "experiments/metrics"


# ---------- 文本归一化 ----------
def normalize(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_rows_and_refs():
    rows = list(csv.DictReader(open(TEST_CSV, encoding="utf-8")))
    refs = {r["utt_id"]: r.get("ref_text", "") for r in rows if r.get("ref_text")}
    if not refs and os.path.exists(TRANS_CSV):
        for r in csv.DictReader(open(TRANS_CSV, encoding="utf-8")):
            refs[r["utt_id"]] = r["ref_text"]
    return rows, refs


# ---------- 说话人编码器 ----------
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


# ---------- EER ----------
def compute_eer(same_scores, diff_scores):
    best_eer, best_thr = 1.0, 0.0
    n_same, n_diff = len(same_scores), len(diff_scores)
    for t in sorted(set(same_scores + diff_scores)):
        far = sum(1 for s in diff_scores if s >= t) / n_diff
        frr = sum(1 for s in same_scores if s < t) / n_same
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer, best_thr = eer, t
    return best_eer, best_thr


# ---------- WER ----------
def transcribe(model, wav_path):
    wav, _ = librosa.load(wav_path, sr=16000)
    wav = wav.astype(np.float32)
    return model.transcribe(wav, language="en")["text"].strip()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, official = load_rows_and_refs()

    # 1. 提取嵌入
    enc = load_encoder()
    emb_ref = extract(enc, REF)
    src_embs, anon_embs = {}, {}
    for r in rows:
        utt, src = r["utt_id"], r["src_wav_path"]
        src_embs[utt] = extract(enc, src)
        for a in ALPHAS:
            p = f"experiments/metrics/anonymous_audio/alpha_{a}/{utt}/{utt}_trump_0.wav"
            anon_embs[(utt, a)] = extract(enc, p)

    # 2. SECS + EER
    secs_rows, eer_rows = [], []
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r["utt_id"])
    for r in rows:
        utt, spk = r["utt_id"], r["speaker_id"]
        for a in ALPHAS:
            s_src = cos(src_embs[utt], anon_embs[(utt, a)])
            s_ref = cos(emb_ref, anon_embs[(utt, a)])
            secs_rows.append([utt, spk, a, f"{s_src:.6f}", f"{s_ref:.6f}"])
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
        eer_rows.append([a, len(same_scores), len(diff_scores), f"{eer:.4f}", f"{thr:.4f}"])

    # 3. WER（reference = 官方人工转写）
    print("loading whisper base ...")
    wmodel = whisper.load_model("base")
    wer_rows, detail_rows, baseline_rows = [], [], []
    baseline_vals = []
    for r in rows:
        utt, src = r["utt_id"], r["src_wav_path"]
        ref = official.get(utt, "")
        src_hyp = transcribe(wmodel, src)
        bw = float(jiwer.wer(normalize(ref), normalize(src_hyp))) if ref else float("nan")
        baseline_vals.append(bw)
        baseline_rows.append([utt, f"{bw:.6f}"])
        detail_rows.append([utt, "source", ref, src_hyp, f"{bw:.6f}"])
        for a in ALPHAS:
            anon = f"experiments/metrics/anonymous_audio/alpha_{a}/{utt}/{utt}_trump_0.wav"
            hyp = transcribe(wmodel, anon)
            wer = float(jiwer.wer(normalize(ref), normalize(hyp))) if ref else float("nan")
            wer_rows.append([utt, a, f"{wer:.6f}"])
            detail_rows.append([utt, a, ref, hyp, f"{wer:.6f}"])

    # 4. 写 CSV + join
    def write_csv(name, header, data):
        with open(os.path.join(OUT_DIR, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)

    write_csv("metrics_secs.csv", ["utt_id", "speaker_id", "alpha", "secs_src_anon", "secs_ref_anon"], secs_rows)
    write_csv("metrics_eer.csv", ["alpha", "n_same", "n_diff", "EER", "threshold"], eer_rows)
    write_csv("metrics_wer.csv", ["utt_id", "alpha", "wer"], wer_rows)
    write_csv("metrics_wer_detail.csv", ["utt_id", "alpha", "ref_text", "hyp_text", "wer"], detail_rows)
    write_csv("metrics_wer_baseline.csv", ["utt_id", "wer_src_vs_official"], baseline_rows)

    # join SECS + WER
    wer_map = {(r[0], r[1]): r[2] for r in wer_rows}
    combined = [r + [wer_map[(r[0], r[2])]] for r in secs_rows]
    write_csv("combined_privacy_utility.csv",
              ["utt_id", "speaker_id", "alpha", "secs_src_anon", "secs_ref_anon", "wer"], combined)

    for a in ALPHAS:
        vals = [float(x[2]) for x in wer_rows if x[1] == a]
        if vals:
            print(f"[mean] alpha={a} WER={sum(vals)/len(vals):.4f}")
    good = [v for v in baseline_vals if v == v]
    if good:
        print(f"[mean] Whisper 源音频基线 WER={sum(good)/len(good):.4f}")
    print("[done] metrics_secs.csv / metrics_eer.csv / metrics_wer.csv / metrics_wer_detail.csv / "
          "metrics_wer_baseline.csv / combined_privacy_utility.csv")


if __name__ == "__main__":
    main()
