#!/usr/bin/env python
"""核心任务二：单参考 vs 多参考的说话人相似度（SECS）计算。

对每组输出（单参考/多参考，各 3 次运行）计算：
  SECS(源→输出)、SECS(refA→输出)、SECS(refB→输出)、SECS(refC→输出)、max(参考相似度)
并对 3 次运行取均值/标准差，输出 CSV。

用法（仓库根目录）:
  python metrics_multiref.py
"""
import glob
import os
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"

SRC = "test_waves/azuma_0.wav"
REFS = {
    "refA_trump": "test_waves/trump_0.wav",
    "refB_8555": "test_waves/libri_8555_spk8555.wav",
    "refC_121": "test_waves/libri_121_female.wav",
}
GROUPS = {
    "single": "experiments/multiref/single_ref_alpha0.8/run_*",
    "multi": "experiments/multiref/multi_ref_alpha0.8/run_*",
}


def load_encoder(device="cuda"):
    cfg = OmegaConf.load(CFG)
    enc = hydra.utils.instantiate(cfg).to(device).eval()
    enc.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    for p in enc.parameters():
        p.requires_grad = False
    return enc


@torch.no_grad()
def extract(enc, wav_path, device="cuda"):
    wav, _ = librosa.load(wav_path, sr=16000)
    t = torch.from_numpy(wav).unsqueeze(0).float().to(device)
    feat = kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat_lens = torch.tensor([feat.size(0)], dtype=torch.int32).to(device) // 2
    emb = enc(feat.unsqueeze(0), feat_lens)
    return F.normalize(emb, dim=-1).squeeze(0).cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b))


def main():
    enc = load_encoder()
    emb_src = extract(enc, SRC)
    emb_refs = {k: extract(enc, v) for k, v in REFS.items()}

    rows = []
    for gname, pattern in GROUPS.items():
        run_dirs = sorted(glob.glob(pattern))
        for rd in run_dirs:
            wavs = glob.glob(os.path.join(rd, "*.wav"))
            if not wavs:
                print(f"[warn] no wav in {rd}")
                continue
            emb = extract(enc, wavs[0])
            s_src = cos(emb_src, emb)
            s_refs = {k: cos(emb_refs[k], emb) for k in emb_refs}
            max_ref = max(s_refs.values())
            rows.append({
                "config": gname,
                "run": os.path.basename(rd),
                "SECS_src": s_src,
                "SECS_refA": s_refs["refA_trump"],
                "SECS_refB": s_refs["refB_8555"],
                "SECS_refC": s_refs["refC_121"],
                "max_ref": max_ref,
            })
            print(f"{gname:6} {os.path.basename(rd):6} "
                  f"src={s_src:+.3f} refA={s_refs['refA_trump']:+.3f} "
                  f"refB={s_refs['refB_8555']:+.3f} refC={s_refs['refC_121']:+.3f} "
                  f"max_ref={max_ref:+.3f}")

    # 汇总 mean/std
    print("\n=== 汇总（3 次运行 mean ± std）===")
    agg = {}
    for gname in ["single", "multi"]:
        grp = [r for r in rows if r["config"] == gname]
        if not grp:
            continue
        agg[gname] = {}
        for key in ["SECS_src", "SECS_refA", "SECS_refB", "SECS_refC", "max_ref"]:
            vals = [r[key] for r in grp]
            agg[gname][key] = (float(np.mean(vals)), float(np.std(vals)))
            print(f"{gname:6} {key:12} = {np.mean(vals):+.4f} ± {np.std(vals):.4f}")

    # 写 CSV（明细）
    out = "experiments/multiref/metrics_multiref.csv"
    os.makedirs("experiments/multiref", exist_ok=True)
    with open(out, "w") as f:
        f.write("config,run,SECS_src,SECS_refA,SECS_refB,SECS_refC,max_ref\n")
        for r in rows:
            f.write(f"{r['config']},{r['run']},{r['SECS_src']:.6f},"
                    f"{r['SECS_refA']:.6f},{r['SECS_refB']:.6f},"
                    f"{r['SECS_refC']:.6f},{r['max_ref']:.6f}\n")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
