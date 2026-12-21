"""给 A040 生成校准文件。

论文方法要先用一批干净语音估计"没有水印时投影的分布"，得到 mu / sigma / tau。
这一步和请求无关，做一次存盘即可，服务启动后直接复用。

用法：
    python server/calibrate_a040.py --audio_dir <干净语音目录> [--view snac_24] [--max_files 42]

干净语音从哪来：自己录 40 条左右 5 秒以上的语音最省事；也可以用公开数据集里的朗读片段。
关键是"干净且不含水印"，内容和测试集不要重叠。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service, available_views, lm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 Latent-Mark 校准文件")
    ap.add_argument("--audio_dir", required=True, help="干净语音目录")
    ap.add_argument("--view", default="snac_24", help="编解码器视图，默认 snac_24")
    ap.add_argument("--axis", default="cluster", choices=["cluster", "pca", "random"])
    ap.add_argument("--k", type=float, default=1.5, help="tau = mu + k*sigma 里的 k")
    ap.add_argument("--seconds", type=float, default=5.0, help="每条语音取前多少秒")
    ap.add_argument("--frames_per_file", type=int, default=512)
    ap.add_argument("--max_files", type=int, default=42)
    args = ap.parse_args()

    views = available_views()
    if args.view not in views:
        print(f"视图 {args.view} 不可用，当前可用：{views}", file=sys.stderr)
        return 2

    folder = Path(args.audio_dir)
    if not folder.is_dir():
        print(f"目录不存在：{folder}", file=sys.stderr)
        return 2

    files = lm.list_audio_files(str(folder), recursive=True)
    if not files:
        print(f"{folder} 里没有找到音频文件（支持 wav/flac/mp3/ogg）", file=sys.stderr)
        return 2
    files = files[: args.max_files]
    print(f"用 {len(files)} 条语音校准视图 {args.view}（每条取前 {args.seconds:g} 秒）")

    service = A040Service()
    payload = service.save_calibration(
        view=args.view, axis=args.axis, k=args.k, files=files,
        seconds=args.seconds, frames_per_file=args.frames_per_file,
    )
    for name, c in payload["calib"].items():
        print(f"  {name}: mu={c.mu:.4f} sigma={c.sigma:.4f} tau={c.tau:.4f} "
              f"alpha={c.alpha:.4f} n_files={c.n_files} n_frames={c.n_frames}")
    print(f"已写入 {service.calib_path(args.view, args.axis, args.k)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
