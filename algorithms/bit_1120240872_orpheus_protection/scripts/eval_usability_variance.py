"""可用性口径的方差版:对已有 variance 链(var_raw_i / var_adv_i)批量转写,
给出 CER(克隆 vs 真实人声转写)的均值±σ——歌词破坏效应的显著性判定。
用法:python scripts/eval_usability_variance.py --tag e_full_umx
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402

from scripts.run_protected_eval import ROOT  # noqa: E402
from scripts.eval_clone_usability import load16, transcribe, cer  # noqa: E402


def collect_cers(exp: Path, truth_txt: str):
    rows = {}
    for side in ("raw", "adv"):
        cers = []
        d = exp / f"var_{side}_0"
        i = 0
        while (exp / f"var_{side}_{i}").exists():
            conv = sorted((exp / f"var_{side}_{i}" / "converted").glob("*.wav"))
            if conv:
                txt = transcribe(load16(conv[0]))
                cers.append(cer(truth_txt, txt))
            i += 1
        rows[side] = cers
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    exp = ROOT / "experiments/main" / args.tag
    res = json.loads((exp / "result.json").read_text())
    truth_p = ROOT / "experiments/baseline/clips" / res["clip"].replace("_mix.wav", "_voc.wav")
    truth_txt = transcribe(load16(truth_p))

    rows = collect_cers(exp, truth_txt)
    import statistics as st
    out = {"tag": args.tag, "truth": truth_txt[:60]}
    for side in ("raw", "adv"):
        v = rows[side]
        out[f"CER_{side}"] = v
        if len(v) > 1:
            out[f"CER_{side}_mean±std"] = [round(st.mean(v), 3), round(st.stdev(v), 3)]
    (exp / "usability_variance.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
