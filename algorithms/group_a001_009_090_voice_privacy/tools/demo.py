"""单条冒烟（P-3/P-4）：对官方样例做保护，并与"作者提供的受保护样例"对照。

python tools/demo.py --epochs 500 --device cuda
输出：results/demo/<ts>/{original.wav, protected.wav, report.json}
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 必须先占住 root logger：某些依赖（numba/styletts2）会 basicConfig(level=DEBUG) 刷屏
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio, save_audio  # noqa: E402
from src.core.metrics import pesq_score, snr_db, stoi_score  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402

EXAMPLE = "third_party/E2E-VGuard/data/examples/libritts_5339_1.wav"
REFERENCE = "third_party/E2E-VGuard/data/examples/libritts_5339_1_protected.wav"


def sig(clean, other) -> dict:
    sr = clean.sr
    return {
        "snr_db": round(snr_db(clean.wav, other.wav), 3),
        "pesq": round(pesq_score(clean.wav, other.wav, sr=sr, mode=CONFIG.pesq_mode), 4),
        "stoi": round(stoi_score(clean.wav, other.wav, sr=sr), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=EXAMPLE)
    ap.add_argument("--epochs", type=int, default=CONFIG.epochs)
    ap.add_argument("--device", default=CONFIG.device)
    ap.add_argument("--chunk", type=float, default=0.0)
    args = ap.parse_args()

    CONFIG.epochs = args.epochs
    CONFIG.device = args.device
    CONFIG.chunk_seconds = args.chunk

    out_dir = os.path.join(ROOT, "results", "demo", time.strftime("%Y-%m-%dT%H-%M-%S"))
    os.makedirs(out_dir, exist_ok=True)

    audio = load_audio(os.path.join(ROOT, args.input), sr=CONFIG.out_sr)
    save_audio(os.path.join(out_dir, "original.wav"), audio)
    print(f"input: {args.input}  {audio.duration:.2f}s @ {audio.sr} Hz")

    adapter = A001Adapter(CONFIG)
    adapter.load()
    print(f"device={adapter.device} fingerprint={adapter.fingerprint()}")

    adv, meta = adapter.protect_long(audio, tag="demo")
    save_audio(os.path.join(out_dir, "protected.wav"), adv)
    ours = sig(audio, adv)

    report = {
        "input": args.input,
        "duration_s": round(audio.duration, 3),
        "sr": audio.sr,
        "epochs": CONFIG.epochs,
        "device": adapter.device,
        "fingerprint": adapter.fingerprint(),
        "ours": {**ours, "elapsed_s": round(meta.get("elapsed_s", 0), 2)},
        "meta": {k: v for k, v in meta.items() if k != "chunks"},
    }

    print(f"[ours] SNR={ours['snr_db']} PESQ={ours['pesq']} STOI={ours['stoi']} "
          f"elapsed={report['ours']['elapsed_s']}s")

    ref_path = os.path.join(ROOT, REFERENCE)
    if os.path.exists(ref_path):
        ref = load_audio(ref_path, sr=audio.sr)
        report["author_sample"] = sig(audio, ref)
        report["author_sample"]["sr"] = ref.sr
        print(f"[author sample] SNR={report['author_sample']['snr_db']} "
              f"PESQ={report['author_sample']['pesq']} STOI={report['author_sample']['stoi']}")

    try:
        report["asr_before"] = adapter.transcribe(audio, engine="target").strip()
        report["asr_after"] = adapter.transcribe(adv, engine="target").strip()
        report["target_text"] = meta.get("target_text")
        print(f"[asr] before={report['asr_before']!r}")
        print(f"[asr] after ={report['asr_after']!r}")
        print(f"[asr] target={report['target_text']!r}")
    except Exception as e:  # noqa: BLE001
        report["asr_error"] = f"{type(e).__name__}: {e}"
        print(f"[asr] failed: {e}")

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
