#!/usr/bin/env python
"""核心任务三：流式模拟计时（chunk 行为 + 首包延迟）。

monkey-patch process_one_chunk 记录每个 chunk 的处理耗时，
输出：总耗时、chunk 数、首包耗时、平均 chunk 耗时。

用法（仓库根目录）:
  python measure_stream.py
"""
import os
import time
from streamvoiceanonplus.legacy import InferenceWrapper

CKPT = "pretrained_checkpoints/dual_ar_delay_0_8.pth"
SRC = "test_waves/azuma_0.wav"
REF = "test_waves/trump_0.wav"
FRAME_MS = 2048 / 44100 * 1000  # 单帧时长 ≈ 46.4ms


def run(delay, compile_ar=True):
    w = InferenceWrapper(None, CKPT, compile_ar=compile_ar, model="base")
    native = w.engine.wrapper
    orig = native.process_one_chunk
    times = []

    def patched(chunk, *a, **kw):
        t0 = time.perf_counter()
        r = orig(chunk, *a, **kw)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms
        return r

    native.process_one_chunk = patched
    out_dir = f"experiments/delay_gradient_stream/delay_{delay}"
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.perf_counter()
    w.stream_infer(SRC, REF, out_dir=out_dir, decode_chunk_frames=1,
                   delay=delay, alpha=0.8)
    t_total = time.perf_counter() - t_start
    w.close()
    return t_total, times


def main():
    for d in [2, 4, 0]:  # 先跑缓存命中的 2/4，再跑会重编译的 0
        t_total, times = run(d, compile_ar=True)
        first = times[0] if times else float("nan")
        avg = sum(times) / len(times) if times else float("nan")
        theo_first = d * FRAME_MS  # 理论首包延迟（delay × 帧时长）
        print(f"delay={d}  total={t_total:.2f}s  chunks={len(times)}  "
              f"first_chunk={first:.1f}ms  avg_chunk={avg:.1f}ms  "
              f"theoretical_delay={theo_first:.1f}ms")


if __name__ == "__main__":
    main()
