#!/usr/bin/env python
"""核心任务四 · Step 5：用 Whisper 计算 WER（相对 LibriSpeech 官方人工转写的真实 WER）。

改进点（相对旧版）：
  1. reference 改用 LibriSpeech 官方人工转写（official_transcripts.csv / test_set.csv 的 ref_text），
     不再用“Whisper 转写源音频”当 reference；
  2. 同时报告 Whisper 对源音频的**基线 WER**（源 ASR 本身误差水平）；
  3. 逐句保存源转写 / 匿名转写 / 官方文本 / WER 明细到 metrics_wer_detail.csv，便于审计；
  4. 计算 WER 前统一归一化（小写、去标点、压缩空白），避免大小写/标点抬高 WER。

输出（experiments/metrics/）：
  metrics_wer.csv          列: utt_id, alpha, wer           （匿名音频相对官方文本）
  metrics_wer_detail.csv   列: utt_id, alpha, ref_text, hyp_text, wer
  metrics_wer_baseline.csv 列: utt_id, wer_src_vs_official   （Whisper 源音频基线）

用法（仓库根目录）:
  python metrics_wer.py
"""
import csv
import os
import re

import librosa
import numpy as np
import whisper
import jiwer

TEST_CSV = "experiments/metrics/test_set.csv"
TRANS_CSV = "experiments/metrics/official_transcripts.csv"
OUT_DIR = "experiments/metrics"
ALPHAS = ["0.8", "0.6"]


def normalize(text: str) -> str:
    """统一小写、去标点、压缩空白（LibriSpeech 官方文本为英文大写含标点）。"""
    s = (text or "").lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)   # 保留字母/数字/撇号
    s = re.sub(r"\s+", " ", s).strip()
    return s


def transcribe(model, wav_path):
    wav, _ = librosa.load(wav_path, sr=16000)
    wav = wav.astype(np.float32)
    return model.transcribe(wav, language="en")["text"].strip()


def load_rows():
    rows = list(csv.DictReader(open(TEST_CSV, encoding="utf-8")))
    refs = {r["utt_id"]: r.get("ref_text", "") for r in rows if r.get("ref_text")}
    # 兼容旧 test_set.csv（无 ref_text 列）：从 official_transcripts.csv 读取
    if not refs and os.path.exists(TRANS_CSV):
        for r in csv.DictReader(open(TRANS_CSV, encoding="utf-8")):
            refs[r["utt_id"]] = r["ref_text"]
    return rows, refs


def main():
    print("loading whisper base ...")
    model = whisper.load_model("base")
    rows, official = load_rows()

    os.makedirs(OUT_DIR, exist_ok=True)
    detail_rows, baseline_rows, wer_rows = [], [], []

    # 1) Whisper 对源音频的基线 WER（相对官方文本）
    baseline_vals = []
    for r in rows:
        utt, src = r["utt_id"], r["src_wav_path"]
        ref = official.get(utt, "")
        src_hyp = transcribe(model, src)
        if ref:
            bw = float(jiwer.wer(normalize(ref), normalize(src_hyp)))
        else:
            bw = float("nan")
        baseline_vals.append(bw)
        baseline_rows.append([utt, f"{bw:.6f}"])
        detail_rows.append([utt, "source", ref, src_hyp, f"{bw:.6f}"])
        print(f"[baseline] {utt} srcWER={bw:.4f}", flush=True)

    # 2) 匿名音频 WER（相对官方文本）
    for r in rows:
        utt = r["utt_id"]
        ref = official.get(utt, "")
        for a in ALPHAS:
            anon = f"experiments/metrics/anonymous_audio/alpha_{a}/{utt}/{utt}_trump_0.wav"
            hyp = transcribe(model, anon)
            wer = float(jiwer.wer(normalize(ref), normalize(hyp))) if ref else float("nan")
            wer_rows.append([utt, a, f"{wer:.6f}"])
            detail_rows.append([utt, a, ref, hyp, f"{wer:.6f}"])
            print(f"{utt} alpha={a} WER={wer:.4f}  hyp={hyp[:50]}", flush=True)

    def write(name, header, data):
        with open(os.path.join(OUT_DIR, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)

    write("metrics_wer.csv", ["utt_id", "alpha", "wer"], wer_rows)
    write("metrics_wer_detail.csv", ["utt_id", "alpha", "ref_text", "hyp_text", "wer"], detail_rows)
    write("metrics_wer_baseline.csv", ["utt_id", "wer_src_vs_official"], baseline_rows)

    # 汇总打印
    for a in ALPHAS:
        vals = [float(x[2]) for x in wer_rows if x[1] == a]
        if vals:
            print(f"[mean] alpha={a} WER={sum(vals)/len(vals):.4f}")
    good = [v for v in baseline_vals if v == v]
    if good:
        print(f"[mean] Whisper 源音频基线 WER={sum(good)/len(good):.4f}")
    print("[saved] metrics_wer.csv / metrics_wer_detail.csv / metrics_wer_baseline.csv")


if __name__ == "__main__":
    main()
