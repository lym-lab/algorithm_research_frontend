"""a090 评测冒烟：用 VPC 的 asv_orig 模型 + Whisper 计算（代理）隐私与效用指标。

完整论文协议需要 VPC 的 trials 文件与全部数据；这里先在"最小数据集"上验证
**评测代码路径**：
    - 隐私：EER（enroll/trial 余弦分数）或 anon-vs-orig 的相似度
    - 效用：Whisper 转写 vs 参考文本的 WER/MER

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_eval.py \
        --orig-dir third_party/speaker-anonymization/data/vpc_data/_wavs \
        --anon-dir third_party/results/vpc/anon_speech/ims_sttts/libri_dev_enrolls \
        --text   third_party/speaker-anonymization/data/vpc_data/libri_dev_enrolls/text
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)

ASV_DIR = "/opt/e2e/checkpoints/a090/asv_orig/exp/asv_orig"


def load_asv():
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(source=ASV_DIR, savedir=ASV_DIR, run_opts={"device": "cpu"})


def embed(model, path):
    import torch

    from src.core.io import load_audio

    a = load_audio(path, sr=16000)
    with torch.no_grad():
        e = model.encode_batch(torch.from_numpy(a.wav).float().unsqueeze(0))
    return e.squeeze().cpu().numpy()


def cosine(a, b):
    import numpy as np

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-dir", default=os.path.join(REPO, "data/vpc_data/_wavs"))
    ap.add_argument("--anon-dir",
                    default="/opt/e2e/third_party/results/vpc/anon_speech/ims_sttts/libri_dev_enrolls")
    ap.add_argument("--text", default=os.path.join(REPO, "data/vpc_data/libri_dev_enrolls/text"))
    ap.add_argument("--whisper-pt", default=os.path.join(ROOT, "checkpoints/whisper/large-v3.pt"))
    args = ap.parse_args()

    texts = {}
    for line in open(args.text, encoding="utf-8"):
        p = line.strip().split(" ", 1)
        if len(p) == 2:
            texts[p[0]] = p[1]

    asv = load_asv()
    import whisper

    from src.core.metrics import wer as wer_fn

    w = whisper.load_model(args.whisper_pt, device="cpu")

    print(f"{'utt':16s} {'sim(orig,anon)':>14s} {'WER':>6s}")
    sims, wers = [], []
    for f in sorted(os.listdir(args.anon_dir)):
        if not f.endswith(".wav"):
            continue
        utt = f[:-4]
        anon = os.path.join(args.anon_dir, f)
        orig = os.path.join(args.orig_dir, f)
        if not os.path.exists(orig):
            continue
        s = cosine(embed(asv, orig), embed(asv, anon))
        hyp = w.transcribe(anon, language="en")["text"]
        wv = wer_fn(texts.get(utt, ""), hyp)
        sims.append(s)
        wers.append(wv)
        print(f"{utt:16s} {s:14.4f} {wv:6.3f}")

    if sims:
        print(f"\nmean sim={sum(sims)/len(sims):.4f}  mean WER={sum(wers)/len(wers):.4f}  n={len(sims)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
