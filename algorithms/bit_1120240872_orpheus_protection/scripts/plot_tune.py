"""调参/实验结果汇总:读取 experiments/main/results.ndjson,输出排序表与最优配置。

用法:python scripts/plot_tune.py [--ndjson experiments/main/results.ndjson]
排序键:SIS(cloneAdv,target) 降幅(raw→adv)最大者优先;SNR 15~28dB 视为贴近论文(~20dB)的合格区间。
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndjson", default="experiments/main/results.ndjson")
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.ndjson).read_text().splitlines() if l.strip()]

    print(f"{'tag':<16}{'T':>5}{'λ(SEP,ID,PQ)':>18}{'SNR':>7}"
          f"{'R_vs_A':>8}{'tgt_raw':>9}{'tgt_adv':>9}{'Δtgt':>8}")
    out = []
    for r in rows:
        drop = round(r["SIS_cloneRaw_vs_target"] - r["SIS_cloneAdv_vs_target"], 4)
        out.append((drop, r))
    for drop, r in sorted(out, key=lambda x: -x[0]):
        lam = ",".join(str(v) for v in r.get("lam", ["-", "-", "-"]))
        print(f"{r['tag']:<16}{r['T']:>5}{lam:>18}{r['SNR_dB']:>7}"
              f"{r['SIS_cloneRaw_vs_cloneAdv']:>8}{r['SIS_cloneRaw_vs_target']:>9}"
              f"{r['SIS_cloneAdv_vs_target']:>9}{drop:>8}")

    best_drop, best = out[0] if out else (0, None)
    if best:
        ok_snr = 12 <= best["SNR_dB"] <= 28
        print(f"\n最优(降幅最大): {best['tag']}  Δ={best_drop}  SNR={best['SNR_dB']}dB"
              f"{'(SNR合格)' if ok_snr else '(注意:SNR偏离论文~20dB区间)'}")


if __name__ == "__main__":
    main()
