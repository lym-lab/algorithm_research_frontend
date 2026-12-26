"""a090 单文件入口：一条 wav -> 同内容、不同音色的 wav（CPU）。

用法：
    .py310\\python.exe tools/a090_smoke.py --input in.wav --out out.wav
    .py310\\python.exe tools/a090_smoke.py --input in.wav --out out.wav --text "hello world"

不给 `--text` 时用 Whisper-large-v3 转写（checkpoints/whisper/large-v3.pt）。

设计说明：真正干活的是 `src/plugins/a090/engine.py`，本脚本只做 CLI，
避免 adapter 和 CLI 各写一份链路。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="a090 单文件匿名化（Whisper + GAN + ToucanTTS，CPU）")
    ap.add_argument("--input", required=True, help="输入 wav/mp3/flac")
    ap.add_argument("--out", required=True, help="输出 16 kHz wav")
    ap.add_argument("--text", default=None, help="可选：直接给文本，跳过 Whisper")
    ap.add_argument("--lang", default="en", help="TTS 语言（默认 en；cs 需要 HF 语言识别模型）")
    ap.add_argument("--num-sampled", type=int, default=200, help="GAN 采样条数（论文 5000，demo 200）")
    ap.add_argument("--sim-threshold", type=float, default=0.7, help="ECAPA 余弦阈值（论文 0.7）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=16,
                    help="torch CPU 线程数（默认 16；0=不动 torch 默认，给其他任务让核）")
    ap.add_argument("--json", action="store_true", help="把 meta 以 json 打到 stdout")
    args = ap.parse_args(argv)

    # 本进程绝不碰 GPU（即使外部环境有 CUDA）
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from src.core.io import load_audio, save_audio
    from src.plugins.a090.engine import A090Engine

    audio = load_audio(args.input, sr=None)
    print(f"[a090] input {args.input} dur={audio.duration:.2f}s sr={audio.sr}", flush=True)

    eng = A090Engine(
        root=ROOT,
        num_sampled=args.num_sampled,
        sim_threshold=args.sim_threshold,
        seed=args.seed,
        lang=args.lang,
        cpu_threads=(args.threads or None),
    )
    t0 = time.time()
    out, meta = eng.run(audio, text=args.text)
    save_audio(args.out, out)

    print(f"[a090] load={meta['load_s']}s asr={meta['asr_s']}s embed={meta['embed_s']}s "
          f"gan={meta['gan_s']}s tts={meta['tts_s']}s total={time.time() - t0:.2f}s", flush=True)
    print(f"[a090] text: {meta['text']!r}", flush=True)
    print(f"[a090] out {args.out} dur={out.duration:.2f}s sr={out.sr} "
          f"ratio={meta['duration_ratio']}", flush=True)
    print(f"[a090] ECAPA cosine(original, anon) = {meta['secs_before_after']:.3f} "
          f"(threshold {args.sim_threshold})", flush=True)
    if args.json:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
