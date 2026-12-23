#!/usr/bin/env python3
import argparse
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO = os.path.join(ROOT, "voice-anon-simple", "Projected CFG Anonymization")
sys.path.insert(0, REPO)
from modules.campplus.DTDNN import CAMPPlus  # noqa: E402


def embedding(model, wav_path):
    wav, _ = librosa.load(wav_path, sr=16000, mono=True)
    feat = torchaudio.compliance.kaldi.fbank(
        torch.tensor(wav).unsqueeze(0),
        num_mel_bins=80,
        dither=0,
        sample_frequency=16000,
    )
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat = feat.unsqueeze(0)
    lens = torch.LongTensor([feat.size(1) // 2])
    with torch.no_grad():
        emb = model(feat, lens)
    return torch.nn.functional.normalize(emb, dim=-1).squeeze(0)


def cosine(a, b):
    return float(torch.dot(a, b))


def audio_stats(path):
    x, sr = sf.read(path, always_2d=False)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    peak = float(np.max(np.abs(x)) + 1e-12)
    return {
        "sample_rate": int(sr),
        "duration_sec": round(len(x) / sr, 3),
        "rms_dbfs": round(20 * np.log10(rms), 2),
        "peak_dbfs": round(20 * np.log10(peak), 2),
        "clipped_ratio": round(float(np.mean(np.abs(x) >= 0.999)), 6),
        "silent_ratio": round(float(np.mean(np.abs(x) < 1e-4)), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--reference", action="append", default=[], help="label=path")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    model = CAMPPlus(feat_dim=80, embedding_size=192)
    state = torch.load(
        os.path.join(REPO, "pretrained", "campplus", "campplus_cn_common.bin"),
        map_location="cpu",
        mmap=True,
    )
    # CAMPPlus.load_state_dict remaps xvector.* keys but returns None; mirror it
    # while using the base Module loader so missing/unexpected keys are visible.
    remapped = {
        k.replace("xvector.stats", "stats").replace("xvector.dense", "dense"): v
        for k, v in state.items()
    }
    missing, unexpected = torch.nn.Module.load_state_dict(model, remapped, strict=False)
    matched = len(model.state_dict()) - len(missing)
    print(f"CAM++ load: matched={matched} missing={len(missing)} unexpected={len(unexpected)}", file=sys.stderr)
    if matched == 0:
        raise RuntimeError("CAM++ checkpoint did not match any model weight")
    model.eval()

    src = embedding(model, args.source)
    out = embedding(model, args.output)
    result = {
        "source": os.path.abspath(args.source),
        "output": os.path.abspath(args.output),
        "cosine_source_output": round(cosine(src, out), 6),
        "audio": {"source": audio_stats(args.source), "output": audio_stats(args.output)},
        "references": {},
    }
    for item in args.reference:
        label, path = item.split("=", 1)
        emb = embedding(model, path)
        result["references"][label] = {
            "path": os.path.abspath(path),
            "cosine_source": round(cosine(src, emb), 6),
            "cosine_output": round(cosine(out, emb), 6),
            "audio": audio_stats(path),
        }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
