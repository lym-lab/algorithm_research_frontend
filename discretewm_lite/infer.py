"""Command-line wrapper around the frozen embed/extract API."""

from __future__ import annotations

import argparse
import json

from .api import embed, extract


def main() -> None:
    parser = argparse.ArgumentParser(description="DiscreteWM Lite inference")
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed_parser = subparsers.add_parser("embed")
    embed_parser.add_argument("input_path")
    embed_parser.add_argument("output_path")
    embed_parser.add_argument("watermark")
    embed_parser.add_argument("--checkpoint", required=True)
    embed_parser.add_argument("--seed", type=int, default=42)
    embed_parser.add_argument("--position-mode", default="fixed", choices=["fixed", "localized"])

    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("input_path")
    extract_parser.add_argument("bit_length", type=int)
    extract_parser.add_argument("--checkpoint", required=True)
    extract_parser.add_argument("--seed", type=int, default=42)
    extract_parser.add_argument("--position-mode", default="fixed", choices=["fixed", "localized"])

    args = parser.parse_args()
    common = {
        "seed": args.seed,
        "position_mode": args.position_mode,
        "checkpoint_path": args.checkpoint,
    }
    if args.command == "embed":
        result = embed(args.input_path, args.output_path, args.watermark, **common)
    else:
        result = extract(args.input_path, args.bit_length, **common)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
