#!/usr/bin/env python
"""核心任务三：delay 梯度实验 + RTF 测量。

一次性加载模型（避免重复加载干扰 RTF），对 delay=0/2/4 各跑一次离线推理，
分别计时纯推理耗时并计算 RTF = 推理时间 / 音频时长(7.105s)。
可选 --compile 跑一次对比（torch.compile 加速 AR 解码）。

用法（仓库根目录）:
  python measure_delay.py [--compile]
"""
import argparse
import os
import time
from streamvoiceanonplus.legacy import InferenceWrapper

CKPT = "pretrained_checkpoints/dual_ar_delay_0_8.pth"
SRC = "test_waves/azuma_0.wav"
REF = "test_waves/trump_0.wav"
DUR = 7.105  # 输出音频时长（秒）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    w = InferenceWrapper(None, CKPT, compile_ar=args.compile, model="base")
    t_load = time.perf_counter() - t0
    tag = "compile" if args.compile else "no_compile"
    print(f"[{tag}] model load = {t_load:.2f}s")

    for d in [0, 2, 4]:
        out_dir = f"experiments/delay_gradient/delay_{d}"
        if args.compile:
            out_dir = f"experiments/delay_gradient_compile/delay_{d}"
        os.makedirs(out_dir, exist_ok=True)
        t1 = time.perf_counter()
        w.infer(SRC, REF, out_dir=out_dir, delay=d, alpha=0.8)
        ti = time.perf_counter() - t1
        print(f"[{tag}] delay={d}  infer={ti:.2f}s  RTF={ti/DUR:.3f}")

    w.close()


if __name__ == "__main__":
    main()
