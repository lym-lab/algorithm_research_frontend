"""Offline command line interface for WAV embedding and extraction."""

import argparse
import json
import sys

from . import ModelContractError, WatermarkPipeline
from .api import BACKENDS


def main() -> int:
    parser = argparse.ArgumentParser(description="A046 语音水印")
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("embed", help="嵌入水印并输出 WAV")
    write.add_argument("input_wav")
    write.add_argument("output_wav")
    write.add_argument("watermark")
    read = commands.add_parser("extract", help="从已有 WAV 提取并校验")
    read.add_argument("input_wav")
    read.add_argument("--bit-length", type=int, default=8)
    for command in (write, read):
        command.add_argument("--strength", type=float)
        command.add_argument("--backend", choices=BACKENDS, default="baseline")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--position-mode", default="fixed")
        command.add_argument("--checkpoint-path")
    args = parser.parse_args()
    options = {
        "seed": args.seed,
        "position_mode": args.position_mode, "checkpoint_path": args.checkpoint_path,
    }
    try:
        pipeline = WatermarkPipeline(args.backend, strength=args.strength)
        if args.command == "embed":
            result = pipeline.embed(args.input_wav, args.output_wav, args.watermark, **options)
        else:
            result = pipeline.extract(args.input_wav, args.bit_length, **options)
    except (ValueError, OSError, NotImplementedError, ImportError, ModelContractError) as problem:
        print(str(problem), file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["valid"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
