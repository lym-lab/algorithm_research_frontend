"""按论文 Eq.4/5 计算 SPR / DPR（a009 Table 2 的核心指标）。

    SPR = E[ 1( SV( G(x̃,t); θ ) = 0 ) ]   克隆音 vs **受保护音** 判为不同说话人
    DPR = E[ 1( SV( G(x)   ; θ ) = 0 ) ]   克隆音 vs **原始音**   判为不同说话人

架构：TTS 在独立 venv（`/opt/e2e-tts-venv`），ASV 在主 venv。所以本工具
**只读已经生成好的克隆音频**（由 `tools/tts_clone.py --batch` 产出），自己不再 import TTS。

目录约定：
    <clones>/<tts>/<idx>.wav            # tts_clone.py --batch 的输出
    <protected>/<idx>_protected.wav     # a009 的保护后音频（或验证用的替身）

用法：
    /opt/e2e-venv/bin/python tools/spr_dpr.py \
        --manifest librispeech_spk4446_n100 --clones results/clones \
        --protected results/protected --asv ecapa,resnet,campplus --limit 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.asv import THRESHOLDS, get as get_asv  # noqa: E402
from src.core.io import load_audio, read_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clones", required=True, help="<dir>/<tts>/<idx>.wav")
    ap.add_argument("--protected", required=True, help="<idx>_protected.wav")
    ap.add_argument("--tts", default="", help="留空则自动发现 clones 下的子目录")
    ap.add_argument("--asv", default="ecapa")
    ap.add_argument("--thresholds", default="", help="可选：重标定阈值 JSON（calibrate_asv_thresholds.py 输出），同时报告论文阈值与重标定阈值")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path = args.manifest if os.path.isabs(args.manifest) else os.path.join(
        ROOT, "data", "manifests", f"{args.manifest}.jsonl")
    rows = [r for r in read_manifest(path) if r.get("split", "test") == "test"]
    if args.limit:
        rows = rows[: args.limit]
    tts_keys = [t.strip() for t in args.tts.split(",") if t.strip()] or sorted(
        d for d in os.listdir(args.clones) if os.path.isdir(os.path.join(args.clones, d)))
    asv_keys = [a.strip() for a in args.asv.split(",") if a.strip()]

    cal_thresholds: dict[str, float] = {}
    if args.thresholds and os.path.exists(args.thresholds):
        raw_cal = json.load(open(args.thresholds, encoding="utf-8"))
        cal_map = raw_cal.get("thresholds", raw_cal)
        for k, v in cal_map.items():
            if isinstance(v, (int, float)):
                cal_thresholds[k] = float(v)
    print(f"manifest={os.path.basename(path)} n={len(rows)} tts={tts_keys} asv={asv_keys}"
          + (f" calibrated={cal_thresholds}" if cal_thresholds else ""))

    asvs = {k: get_asv(k, "cpu") for k in asv_keys}
    per = {(t, a): {"spr": [], "dpr": [], "spr_cal": [], "dpr_cal": [], "s_prot": [], "s_orig": []}
           for t in tts_keys for a in asv_keys}

    for i, r in enumerate(rows):
        x = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
        pp = os.path.join(args.protected, f"{i:02d}_protected.wav")
        if not os.path.exists(pp):
            print(f"[skip] 缺受保护音频 {pp}")
            continue
        xp = load_audio(pp, sr=16000)
        for t in tts_keys:
            cp = os.path.join(args.clones, t, f"{i:02d}.wav")
            if not os.path.exists(cp):
                print(f"[skip] 缺克隆 {cp}")
                continue
            c = load_audio(cp, sr=16000)
            for a in asv_keys:
                m = asvs[a]
                s_prot = m.similarity(c.wav, xp.wav)
                s_orig = m.similarity(c.wav, x.wav)
                per[(t, a)]["s_prot"].append(s_prot)
                per[(t, a)]["s_orig"].append(s_orig)
                per[(t, a)]["spr"].append(1.0 if s_prot < THRESHOLDS[a] else 0.0)
                per[(t, a)]["dpr"].append(1.0 if s_orig < THRESHOLDS[a] else 0.0)
                if a in cal_thresholds:
                    per[(t, a)]["spr_cal"].append(1.0 if s_prot < cal_thresholds[a] else 0.0)
                    per[(t, a)]["dpr_cal"].append(1.0 if s_orig < cal_thresholds[a] else 0.0)
        print(f"[{i + 1}/{len(rows)}] {os.path.basename(r['path'])}")

    table = []
    for (t, a), v in per.items():
        if not v["spr"]:
            continue
        row = {
            "tts": t, "asv": a, "n": len(v["spr"]),
            "SPR": round(float(np.mean(v["spr"])), 4),
            "DPR": round(float(np.mean(v["dpr"])), 4),
            "mean_sim_prot": round(float(np.mean(v["s_prot"])), 4),
            "mean_sim_orig": round(float(np.mean(v["s_orig"])), 4),
            "threshold_paper": THRESHOLDS[a],
        }
        if v["spr_cal"]:
            row["SPR_calibrated"] = round(float(np.mean(v["spr_cal"])), 4)
            row["DPR_calibrated"] = round(float(np.mean(v["dpr_cal"])), 4)
            row["threshold_calibrated"] = round(cal_thresholds[a], 4)
        table.append(row)
        cal_str = (f" | cal({cal_thresholds[a]:.4f}): SPR={row['SPR_calibrated']:.3f} "
                   f"DPR={row['DPR_calibrated']:.3f}") if v["spr_cal"] else ""
        print(f"{t:14s} {a:8s} n={len(v['spr']):3d} SPR={row['SPR']:.3f} DPR={row['DPR']:.3f}{cal_str}")

    out = args.out or os.path.join(ROOT, "results", "spr_dpr.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"manifest": os.path.basename(path), "tts": tts_keys, "asv": asv_keys,
               "thresholds_paper": {a: THRESHOLDS[a] for a in asv_keys},
               "thresholds_calibrated": {a: cal_thresholds[a] for a in asv_keys if a in cal_thresholds},
               "table": table}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
