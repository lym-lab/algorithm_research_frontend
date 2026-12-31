from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .attacks import ATTACKS
from .audio import load_audio, save_wav
from .baselines import PhaseCodingWatermarker, QIMWatermarker, SSAWWatermarker
from .bits import random_bits
from .manifest import write_manifest
from .metrics import classification_metrics, psnr_db, snr_db
from .security import benchmark_security


def _method(name: str):
    return {"qim": QIMWatermarker, "ssaw": SSAWWatermarker, "phase": PhaseCodingWatermarker}[name]()


def _write_json(path: str | Path, value) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def command_manifest(args) -> None:
    rows = write_manifest(args.raw, args.output)
    print(json.dumps({"files": len(rows), "output": str(Path(args.output).resolve())}, ensure_ascii=False))


def command_embed(args) -> None:
    sr, audio = load_audio(args.input, args.sample_rate, args.ffmpeg)
    bits = random_bits(args.payload_bits, args.seed)
    watermarked, metadata = _method(args.method).embed(audio, bits, sr)
    save_wav(args.output, watermarked, sr)
    record = metadata.to_dict()
    _write_json(args.metadata, record)
    _write_json(args.truth, {"payload": bits.tolist()})
    print(json.dumps({"snr_db": snr_db(audio, watermarked), "psnr_db": psnr_db(audio, watermarked)}))


def command_extract(args) -> None:
    meta = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    _, audio = load_audio(args.input, meta["sample_rate"], args.ffmpeg)
    predicted = _method(meta["method"]).extract(audio, meta)
    result = {"predicted": predicted.tolist()}
    if args.truth:
        truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
        result["metrics"] = classification_metrics(np.asarray(truth["payload"]), predicted)
    _write_json(args.output, result)
    print(json.dumps(result))


def command_attack(args) -> None:
    sr, audio = load_audio(args.input, args.sample_rate, args.ffmpeg)
    function = ATTACKS[args.attack]
    if args.attack in {"lowpass", "highpass"}:
        attacked = function(audio, sr, args.value)
    elif args.attack == "noise":
        attacked = function(audio, args.value, args.seed)
    elif args.attack == "gain":
        attacked = function(audio, args.value)
    elif args.attack == "time_scale":
        attacked = function(audio, args.value)
    elif args.attack == "pitch_shift":
        attacked = function(audio, args.value, sr)
    elif args.attack == "crop":
        attacked = function(audio, args.value)
    elif args.attack == "jitter":
        attacked = function(audio, args.value, args.seed)
    elif args.attack == "requantize":
        attacked = function(audio, int(args.value))
    elif args.attack == "mp3":
        attacked = function(audio, sr, int(args.value), args.ffmpeg)
    else:
        raise ValueError(args.attack)
    save_wav(args.output, attacked, sr)


def command_security(args) -> None:
    message = random_bits(args.bits, args.seed)
    packed = np.packbits(message).tobytes()
    rows = [asdict(row) for row in benchmark_security(packed, args.repeats)]
    _write_json(args.output, rows)
    print(json.dumps(rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="n038b")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--raw", required=True)
    manifest.add_argument("--output", required=True)
    manifest.set_defaults(func=command_manifest)

    embed = subparsers.add_parser("embed")
    embed.add_argument("--method", choices=["qim", "ssaw", "phase"], required=True)
    embed.add_argument("--input", required=True)
    embed.add_argument("--output", required=True)
    embed.add_argument("--metadata", required=True)
    embed.add_argument("--truth", required=True, help="separate private truth file, never extraction input")
    embed.add_argument("--payload-bits", type=int, default=32)
    embed.add_argument("--seed", type=int, default=3801)
    embed.add_argument("--sample-rate", type=int, default=16000)
    embed.add_argument("--ffmpeg")
    embed.set_defaults(func=command_embed)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--input", required=True)
    extract.add_argument("--metadata", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--truth", help="optional scoring-only truth file")
    extract.add_argument("--ffmpeg")
    extract.set_defaults(func=command_extract)

    attack = subparsers.add_parser("attack")
    attack.add_argument("--attack", choices=sorted(ATTACKS), required=True)
    attack.add_argument("--value", type=float, required=True)
    attack.add_argument("--input", required=True)
    attack.add_argument("--output", required=True)
    attack.add_argument("--sample-rate", type=int, default=16000)
    attack.add_argument("--seed", type=int, default=3801)
    attack.add_argument("--ffmpeg")
    attack.set_defaults(func=command_attack)

    security = subparsers.add_parser("security")
    security.add_argument("--bits", type=int, default=256)
    security.add_argument("--seed", type=int, default=3801)
    security.add_argument("--repeats", type=int, default=3)
    security.add_argument("--output", required=True)
    security.set_defaults(func=command_security)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

