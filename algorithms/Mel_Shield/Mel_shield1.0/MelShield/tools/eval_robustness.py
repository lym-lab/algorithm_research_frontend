"""Run the 11 fixed attacks on a watermarked wav and measure BER / PESQ / STOI.

Example (from the MelShield project root, ffmpeg available on PATH):
  python -m tools.eval_robustness --source outputs/example/watermarked.wav \
      --clean-mel outputs/example/clean_mel.npy --baseline outputs/example/baseline.wav \
      --bits 11100100001010101110100111111111 --out-dir outputs/robustness
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from pesq import pesq
from pystoi import stoi

from main.melshield import mel_shield_decode
from utils.attackers import ATTACKS_11, Attacker
from utils.audio import extract_diffwave_mel_from_wav


def read_mono(path: str | Path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def quality(ref: np.ndarray, deg: np.ndarray, sr: int):
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    ref16 = AF.resample(torch.from_numpy(ref), sr, 16000).numpy()
    deg16 = AF.resample(torch.from_numpy(deg), sr, 16000).numpy()
    return float(pesq(16000, ref16, deg16, "wb")), float(stoi(ref16, deg16, 16000))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="watermarked wav")
    parser.add_argument("--clean-mel", type=Path, required=True, help="clean mel .npy used for embedding")
    parser.add_argument("--baseline", type=Path, required=True, help="unwatermarked wav for PESQ/STOI reference")
    parser.add_argument("--bits", required=True, help="expected binary payload")
    parser.add_argument("--key", type=int, default=1234)
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--freq-start", type=int, default=20)
    parser.add_argument("--freq-end", type=int, default=55)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/robustness"))
    args = parser.parse_args()

    clean = np.load(args.clean_mel, allow_pickle=False)
    meta = dict(algo="PRC_CORR", bits_len=len(args.bits), key=args.key,
                freq_range=(args.freq_start, args.freq_end),
                mel_shape=[int(clean.shape[0]), int(clean.shape[1])], alpha=args.alpha)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline, sr = read_mono(args.baseline)
    attacker = Attacker()

    rows = []
    for i, attack in enumerate(ATTACKS_11):
        out_wav = args.out_dir / f"{attack}.wav"
        torch.manual_seed(i)
        attacker.attack_file(str(args.source), str(out_wav), attack)
        detected = extract_diffwave_mel_from_wav(out_wav)
        bits, _ = mel_shield_decode(detected, clean, meta)
        errors = sum(a != b for a, b in zip(args.bits, bits)) + abs(len(args.bits) - len(bits))
        deg, deg_sr = read_mono(out_wav)
        p, s = quality(baseline, deg, sr) if deg_sr == sr else (float("nan"), float("nan"))
        rows.append(dict(attack=attack, bit_errors=errors, bit_accuracy=1 - errors / len(args.bits),
                         pesq=p, stoi=s, output=str(out_wav)))
        print(f"{attack:<12} err={errors:2d}/{len(args.bits)}  PESQ={p:.3f}  STOI={s:.4f}", flush=True)

    (args.out_dir / "robustness.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    exact = sum(r["bit_errors"] == 0 for r in rows)
    print(f"\n{exact}/{len(rows)} attacks with 0 bit errors -> {args.out_dir / 'robustness.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())