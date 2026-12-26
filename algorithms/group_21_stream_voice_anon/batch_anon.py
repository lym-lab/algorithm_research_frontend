#!/usr/bin/env python
"""核心任务四 · Step 2：批量生成匿名音频。

一次加载模型，对测试集每条源音频生成 alpha=0.8 / 0.6 两档匿名输出，
参考固定 trump_0.wav，delay=2。输出到 experiments/metrics/anonymous_audio/alpha_{a}/{utt}/。
"""
import csv
import os
from streamvoiceanonplus.legacy import InferenceWrapper

CKPT = "pretrained_checkpoints/dual_ar_delay_0_8.pth"
REF = "test_waves/trump_0.wav"
ALPHAS = ["0.8", "0.6"]


def main():
    w = InferenceWrapper(None, CKPT, compile_ar=False, model="base")
    rows = list(csv.DictReader(open("experiments/metrics/test_set.csv", encoding="utf-8")))
    print(f"total {len(rows)} utterances x {len(ALPHAS)} alphas = {len(rows)*len(ALPHAS)} runs")
    for r in rows:
        utt, src = r["utt_id"], r["src_wav_path"]
        for a in ALPHAS:
            out_dir = f"experiments/metrics/anonymous_audio/alpha_{a}/{utt}"
            os.makedirs(out_dir, exist_ok=True)
            w.infer(src, REF, out_dir=out_dir, delay=2, alpha=float(a))
            print(f"done {utt} alpha={a}", flush=True)
    w.close()
    print("ALL_DONE")


if __name__ == "__main__":
    main()
