from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.audio import load_audio
from n038b.baselines import PhaseCodingWatermarker, QIMWatermarker, SSAWWatermarker
from n038b.bits import random_bits
from n038b.metrics import classification_metrics, psnr_db, snr_db


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--method", choices=["qim", "ssaw", "phase"], default="qim")
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    _, audio = load_audio(args.audio, 16000, args.ffmpeg)
    watermarker = {"qim": QIMWatermarker(), "ssaw": SSAWWatermarker(), "phase": PhaseCodingWatermarker()}[args.method]
    payload = random_bits(32, 3801)
    watermarked, metadata = watermarker.embed(audio, payload)
    predicted = watermarker.extract(watermarked, metadata)
    print({
        "method": args.method,
        "snr_db": snr_db(audio, watermarked),
        "psnr_db": psnr_db(audio, watermarked),
        **classification_metrics(payload, predicted),
    })


if __name__ == "__main__":
    main()

