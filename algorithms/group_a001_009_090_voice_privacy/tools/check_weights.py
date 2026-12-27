"""校验权重齐全且 sha256 与 weights/manifest.json 一致。

- 只做存在性 + 大小 + （可选）sha256，不加载模型；
- 大文件默认不 hash（8 GB 要几分钟），`--hash` 强制执行；
- 覆盖 a001 / a009 / a090 / XTTS / ASV / Whisper 全部权重。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 路径 -> 期望字节数（0 = 不校验大小）
REQUIRED = {
    # ---- a001 主干 ----
    "checkpoints/VITS/pretrained_ljs.pth": 0,
    "checkpoints/GSV/base_models/gsv-v2final-pretrained/s2G2333k.pth": 0,
    "checkpoints/GSV/base_models/gsv-v2final-pretrained/"
    "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt": 0,
    "checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth": 0,
    "checkpoints/StyleTTS2/base_models/config.yml": 0,
    "checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx": 0,
    "checkpoints/wavlm/pytorch_model.bin": 0,
    "checkpoints/wav2vec2-base-960h/pytorch_model.bin": 0,
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/ASR/epoch_00080.pth": 0,
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/JDC/bst.t7": 0,
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/PLBERT/step_1000000.t7": 0,
    # ---- 声纹（a001 SIM / a009 ASV）----
    "checkpoints/ecapa/embedding_model.ckpt": 0,
    "checkpoints/asv/xvect/embedding_model.ckpt": 0,
    "checkpoints/asv/resnet/embedding_model.ckpt": 0,
    "checkpoints/asv/campplus/campplus_cn_common.bin": 28_036_335,
    "checkpoints/asv/eres2net/pretrained_eres2net_aug.ckpt": 221_210_095,
    # ---- a009 ----
    "checkpoints/a009/ufp_s40_L120_n20.npz": 0,
    # ---- a090 ----
    "checkpoints/a090/ToucanTTS.pt": 0,
    "checkpoints/a090/Vocoder.pt": 0,
    "checkpoints/a090/Aligner.pt": 0,
    "checkpoints/a090/embedding_gan.pt": 0,
    "third_party/speaker-anonymization/anonymization/modules/tts/IMSToucan/"
    "Preprocessing/TextFrontend.py": 0,
    # ---- Whisper ----
    "checkpoints/whisper/base.pt": 0,
    "checkpoints/whisper/large-v3.pt": 0,
    # ---- XTTS-v2（a001 Table 2 单列）----
    "checkpoints/xtts/model.pth": 1_867_929_118,
    "checkpoints/xtts/config.json": 0,
    "checkpoints/xtts/vocab.json": 0,
    "checkpoints/xtts/speakers_xtts.pth": 0,
}

BIG = 800 * 1024 * 1024


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", action="store_true", help="对大文件也算 sha256（慢）")
    args = ap.parse_args()

    manifest_path = os.path.join(ROOT, "weights", "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))

    bad = 0
    for rel, expect in REQUIRED.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"MISSING  {rel}")
            bad += 1
            continue
        size = os.path.getsize(p)
        if expect and size != expect:
            print(f"SIZE-BAD {rel} ({size} != {expect})")
            bad += 1
            continue
        rec = manifest.get(rel.replace("\\", "/"))
        if rec and (args.hash or size <= BIG):
            ok = sha256(p) == rec["sha256"]
            print(f"{'OK      ' if ok else 'SHA-BAD '} {rel} ({size / 1e6:.1f} MB)")
            bad += 0 if ok else 1
        else:
            note = "未登记 sha256" if not rec else "大文件跳过 hash（--hash 可强制）"
            print(f"OK(?)   {rel} ({size / 1e6:.1f} MB, {note})")
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} problem(s)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
