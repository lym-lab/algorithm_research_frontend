# -*- coding: utf-8 -*-
"""裸模型推理演示：语音 -> B6 BN（VQ 前 256 维）+ F0 回归器预测 -> SA HiFi-GAN 重合成 -> 匿名化 wav + 报告 JSON。

用法:
  python run_demo.py                       # 跑 samples/ 下 4 条自带样例
  python run_demo.py --input a.wav [b.wav] # 跑自己的 16k wav（可多条）
  python run_demo.py --cpu                 # 强制 CPU（默认有 CUDA 就用 GPU）
  python run_demo.py --seed 42 --strength 1.0 --out outputs
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import soundfile as sf
import torch

from f0anon.config import SR
from f0anon.features import read_wav
from f0anon.pipeline import get_engine, anonymize


def pick_samples(override_seed=None):
    meta_path = os.path.join(ROOT, "samples", "samples.json")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    jobs = []
    for m in meta["samples"]:
        path = os.path.join(ROOT, "samples", m["file"])
        if override_seed is not None:
            seed, tidx = int(override_seed), None      # 手动指定 seed：目标说话人按 seed 随机
        else:
            seed, tidx = int(m["seed"]), m.get("target_idx")
        jobs.append((path, seed, m.get("uid", ""), m.get("gender", ""), tidx))
    return jobs


def main():
    ap = argparse.ArgumentParser(description="F0 合成说话人匿名化 · 裸模型推理")
    ap.add_argument("--input", nargs="+", default=None, help="自定义 16 kHz wav 路径（可多个）；省略则跑自带 4 条样例")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--seed", type=int, default=None, help="覆盖种子（默认用 samples.json 里每条样例自己的 seed；同 seed 同目标说话人，结果确定）")
    ap.add_argument("--strength", type=float, default=1.0, help="F0 替换强度，1.0=完全用回归器预测值")
    ap.add_argument("--cpu", action="store_true", help="强制用 CPU")
    a = ap.parse_args()

    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    print("device:", dev)
    eng = get_engine(dev)
    print("F0 回归器验证指标（best step）:", {k: round(float(v), 2) for k, v in (eng.get("val") or {}).items()})

    os.makedirs(a.out, exist_ok=True)
    if a.input:
        jobs = [(os.path.abspath(p), 42 if a.seed is None else int(a.seed), "", "", None) for p in a.input]
    else:
        jobs = pick_samples(a.seed)

    rows = []
    for i, (path, seed, uid, gender, tidx) in enumerate(jobs, 1):
        if not os.path.isfile(path):
            print("跳过（不存在）:", path)
            continue
        w = read_wav(path)
        if len(w) < SR // 2:
            print("跳过（不足 0.5 秒）:", path)
            continue
        if len(w) > 180 * SR:
            print("跳过（超过 180 秒）:", path)
            continue
        audio, rep = anonymize(w, eng, dev, seed=seed, strength=a.strength, target_idx=tidx)
        stem = os.path.splitext(os.path.basename(path))[0]
        out_wav = os.path.join(a.out, stem + "_anon.wav")
        out_json = os.path.join(a.out, stem + "_report.json")
        sf.write(out_wav, audio, SR, subtype="PCM_16")
        rep = {"input": path, "uid": uid, "gender": gender, **rep}
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2)
        rows.append((stem, rep))
        print("[%d] %s" % (i, stem))
        print("    时长 %.2fs -> %.2fs | F0 源 %.1f Hz | 回归器预测 %.1f Hz | 输出 %.1f Hz" % (
            rep["duration_src_s"], rep["duration_out_s"], rep["f0_src_median_hz"],
            rep["f0_regressor_pred_median_hz"], rep["f0_anon_median_hz"]))
        print("    清浊音一致率 %.1f%% | 目标说话人 #%d (%s) / 池 %d 人 | 说话人余弦相似度 %.3f" % (
            rep["voiced_acc_pct"], rep["speaker_pool_index"], rep["speaker_pool_name"],
            rep["speaker_pool_size"], rep["speaker_cos_src_anon"]))
        print("    ->", out_wav)
    if not rows:
        print("没有可处理的音频。")
        return
    print("\n完成 %d 条，结果在: %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
