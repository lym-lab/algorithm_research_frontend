import argparse
import os
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="跨模态水印嵌入、语音恢复与篡改定位")
    parser.add_argument("action", choices=["embed", "recover"])
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="新建的输出目录")
    parser.add_argument("--codec", choices=["rgb", "web"], default="rgb")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()
    if not args.video.is_file() or args.video.stat().st_size > 24 * 1024**2:
        parser.error("输入文件不存在或超过 24 MiB。")
    if args.output.exists():
        parser.error("输出目录已存在。")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    from cmw import Inference
    from media import process

    model = Inference(device=args.device)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        items = process(
            model,
            args.video.resolve(),
            work,
            "t005_" + args.action,
            {"codec": args.codec},
        )
        args.output.mkdir(parents=True, exist_ok=False)
        for _, _, name in items:
            print(shutil.copyfile(work / name, args.output / name))


if __name__ == "__main__":
    main()
