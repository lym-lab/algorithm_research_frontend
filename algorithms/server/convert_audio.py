"""把录音统一转成 WAV，并报告原始参数与频带占用。

为什么保留原始采样率：微信语音原始是 8 kHz 单声道低码率，被手机重新编码成 48 kHz AAC 之后，
容器参数变好了，但**内容已经被砍过一刀**。如果转成 16 kHz 再分析，就分不清高频缺失是
微信造成的还是我们自己降采样造成的。所以这里保持 48 kHz，只做单声道合并。

频带占用用"4 kHz 以上能量占比"衡量：如果这个值接近 0，就说明内容确实被 8 kHz 链路压过。

用法：
    python server/convert_audio.py --src "新建文件夹" --dst data/wild
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_audio_any, save_wav  # noqa: E402

SRC_EXT = (".m4a", ".mp3", ".aac", ".amr", ".wav", ".flac", ".ogg", ".silk")


def band_stats(wav, sr: int, split_hz: float = 4000.0):
    """返回 (4kHz 以上能量占比, 8kHz 以上能量占比)。"""
    x = wav[0].numpy().astype(np.float64)
    if x.size < 64:
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    total = spec.sum()
    if total <= 0:
        return 0.0, 0.0
    return float(spec[freqs > split_hz].sum() / total), float(spec[freqs > 8000.0].sum() / total)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="录音所在目录")
    ap.add_argument("--dst", default=str(root / "data" / "wild"))
    ap.add_argument("--rate", type=int, default=0, help="目标采样率，0 表示保持原始")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        print(f"目录不存在：{src}", file=sys.stderr)
        return 2
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in SRC_EXT)
    if not files:
        print(f"{src} 里没有音频文件", file=sys.stderr)
        return 2

    print(f"{'输出文件':<30}{'时长':>8}{'采样率':>9}{'峰值':>8}{'>4kHz':>9}{'>8kHz':>9}")
    for i, f in enumerate(files, 1):
        try:
            wav, sr = load_audio_any(f)
        except Exception as exc:
            print(f"跳过 {f.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if args.rate and args.rate != sr:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, args.rate)
            sr = args.rate
        out = dst / f"wild_{i:02d}.wav"
        save_wav(out, wav, sr)
        hi4, hi8 = band_stats(wav, sr)
        peak = float(wav.abs().max())
        print(f"{out.name:<30}{wav.shape[-1] / sr:>7.2f}s{sr:>9}{peak:>8.3f}{hi4:>9.4f}{hi8:>9.4f}")

    print(f"\n已写入 {dst}，共 {len(list(dst.glob('*.wav')))} 个 WAV")
    print("原始文件保持不动。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
