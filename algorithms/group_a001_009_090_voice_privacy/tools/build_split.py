"""按论文口径构建 train/test 划分的 manifest（固定排序、带 sha256、可复现）。

与 tools/build_manifest.py 的区别：
- build_manifest.py 把一个目录**整体**写成一个 split；
- 本脚本支持 **单说话人 / 指定篇数 / 70-30 划分**，用来复现 a009 论文的
  "LibriSpeech 单个说话人 100 条，70 训练 / 30 测试"设定。

用法：
  # a009：LibriSpeech test-clean 说话人 4446 的 100 条，70/30
  python tools/build_split.py --src data/src/LibriSpeech/test-clean/4446 \
      --speaker 4446 --n 100 --train-ratio 0.7 --out librispeech_spk4446_n100

  # a001：LibriTTS test-clean 跨说话人抽 100 条（全部标 test）
  python tools/build_split.py --src data/src/LibriTTS/test-clean \
      --n 100 --split-all test --out libritts_test_n100

规则：固定按 path 升序、sha256 入 manifest、划分只依赖排序不做随机，
因此两台机器生成的 manifest_sha256 必须完全一致。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def speaker_of(path: str) -> str:
    """兼容三种命名：
    LibriTTS  `1089_134686_0001.wav`      -> 1089
    LibriSpeech `1089-134686-0001.flac`   -> 1089
    仓库样例  `librispeech_p1089-134686-0001.wav` -> 1089
    """
    base = os.path.splitext(os.path.basename(path))[0]
    for part in base.replace("-", "_").split("_"):
        digits = part[1:] if part.startswith("p") else part
        if digits.isdigit():
            return digits
    return base


def collect(src: str) -> list[str]:
    files = []
    for dirpath, _dirnames, filenames in os.walk(src):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                files.append(os.path.join(dirpath, f))
    files.sort()
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="音频根目录（相对仓库根或绝对路径）")
    ap.add_argument("--out", required=True, help="manifest 名（写到 data/manifests/<out>.jsonl）")
    ap.add_argument("--n", type=int, default=0, help="最多取多少条（0=全部）")
    ap.add_argument("--train-ratio", type=float, default=0.0,
                    help="0=全部 test；>0 时按 70/30 这种比例打 train/test 标签")
    ap.add_argument("--split-all", default="test", choices=["train", "dev", "test"],
                    help="不做划分时统一打的标签")
    ap.add_argument("--speaker", default="", help="只保留该说话人（可选）")
    ap.add_argument("--min-dur", type=float, default=0.0, help="最短时长（秒）")
    ap.add_argument("--max-dur", type=float, default=0.0, help="最长时长（秒），0=不限")
    ap.add_argument("--stride", type=int, default=1, help="按排序每隔 N 条取 1 条（跨说话人抽样用）")
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    files = collect(src)
    if args.speaker:
        files = [p for p in files if speaker_of(p) == args.speaker]
    if not files:
        print(f"no audio under {src} (speaker={args.speaker or '-'})")
        return 1

    rows = []
    for p in files:
        a = load_audio(p, sr=None)
        if args.min_dur and a.duration < args.min_dur:
            continue
        if args.max_dur and a.duration > args.max_dur:
            continue
        rows.append({
            "path": os.path.relpath(p, ROOT).replace("\\", "/"),
            "sha256": sha256_file(p),
            "dur": round(a.duration, 3),
            "sr": a.sr,
            "split": args.split_all,
            "spk": speaker_of(p),
        })
    if args.stride > 1:
        rows = rows[:: args.stride]
    if args.n:
        rows = rows[: args.n]
    if args.train_ratio > 0:
        for i, r in enumerate(rows):
            # 交错划分：避免"前 70 条恰好都在前几个 chapter"的偏置
            r["split"] = "train" if (i % 10) < round(args.train_ratio * 10) else "test"

    out = os.path.join(ROOT, "data", "manifests", f"{args.out}.jsonl")
    write_manifest(out, rows)
    n_train = sum(1 for r in rows if r["split"] == "train")
    print(f"{len(rows)} rows ({n_train} train / {len(rows) - n_train} test) -> {out}")
    print(f"manifest_sha256 = {manifest_sha256(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
