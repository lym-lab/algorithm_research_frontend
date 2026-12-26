"""
One-click pretrained checkpoint downloader for Group A069 Recoverable VC Defense.
Downloads official pretrained weights into ./checkpoints/ (for TAs / reproduction):
  - AdaIN-VC (Chou's model, ~36 MB)
  - GE2E d-vector (yistLin/dvector v1.1.1, ~5.8 MB)
  - Optional: FreeVC black-box checkpoints (--with_freevc)
"""
from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path


FILES_CORE = [
    ("adain_vc/attr.pkl", "https://drive.usercontent.google.com/download?id=1O9F6Mzr0oZCgEqh7M8liQIBaGJ1CZzQi&export=download&confirm=t"),
    ("adain_vc/config.yaml", "https://drive.usercontent.google.com/download?id=1fHeeXBf1sP-kAnOZyu5kV8otv_nu8_PU&export=download&confirm=t"),
    ("adain_vc/model.ckpt", "https://drive.usercontent.google.com/download?id=1EL2cgugmx4sP54f6UaKZqJLswkp7amv2&export=download&confirm=t"),
    ("dvector/dvector-step250000.pt", "https://github.com/yistLin/dvector/releases/download/v1.1.1/dvector-step250000.pt"),
    ("dvector/log_melspectrogram.pt", "https://github.com/yistLin/dvector/releases/download/v1.1.1/log_melspectrogram.pt"),
]

FILES_FREEVC = [
    ("freevc/freevc.pth", "https://huggingface.co/spaces/OlaWod/FreeVC/resolve/main/checkpoints/freevc.pth"),
    ("freevc/speaker_encoder/ckpt/pretrained_bak_5805000.pt", "https://huggingface.co/spaces/OlaWod/FreeVC/resolve/main/speaker_encoder/ckpt/pretrained_bak_5805000.pt"),
    ("freevc/wavlm/WavLM-Large.pt", "https://drive.usercontent.google.com/download?id=12-cB34qCTvByWT-QtOcZaqwwO21FLSqU&export=download&confirm=t"),
]


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"  [SKIP] {dst} already exists ({dst.stat().st_size} bytes)")
        return
    print(f"  [GET ] {dst.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    print(f"  [OK  ] {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[1] / "checkpoints"))
    parser.add_argument("--with_freevc", action="store_true", help="Also download FreeVC + WavLM black-box weights (~1.7 GB)")
    args = parser.parse_args()

    root = Path(args.out_dir)
    items = list(FILES_CORE) + (FILES_FREEVC if args.with_freevc else [])
    for rel, url in items:
        download_file(url, root / rel)
    print("\nAll requested checkpoints ready in:", root)


if __name__ == "__main__":
    main()
