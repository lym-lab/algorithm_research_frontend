"""量化攻击链随机性:对同一个 x_adv 重复跑 K 次 Demucs→Seed-VC→SIS,给出 Δ 的均值±标准差。

用途:判定调参表中 Δ 的噪声底——若单次 Δ 的波动 ±0.05,则小于此的差异不可信。
用法:python scripts/eval_variance.py --tag r3_lr1e2_sep10 --runs 3
      (读取 experiments/main/<tag>/x_adv.wav 与 result.json 里的 clip/ref)
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402
from src.metrics import SISMetric  # noqa: E402
from scripts.run_protect_smoke import load  # noqa: E402
from scripts.run_protected_eval import attack_chain, ROOT, SR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    exp = ROOT / "experiments" / "main" / args.tag
    res = json.loads((exp / "result.json").read_text())
    clip = ROOT / "experiments/baseline/clips" / res["clip"]
    ref = ROOT / "experiments/baseline/clips" / res["ref"]

    sis = SISMetric(backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu")
    t_ref = load(ref)

    # 原始侧克隆(每 run 也重跑,两侧噪声都计入)
    raw_sims, adv_sims = [], []
    for i in range(args.runs):
        c_raw = attack_chain(clip, ref, exp / f"var_raw_{i}")
        raw_sims.append(sis.sis(load(c_raw), t_ref, SR).item())
        c_adv = attack_chain(exp / "x_adv.wav", ref, exp / f"var_adv_{i}")
        adv_sims.append(sis.sis(load(c_adv), t_ref, SR).item())
        print(f"run{i}: raw={raw_sims[-1]:.4f} adv={adv_sims[-1]:.4f} "
              f"Δ={raw_sims[-1]-adv_sims[-1]:+.4f}", flush=True)

    drops = [r - a for r, a in zip(raw_sims, adv_sims)]
    report = {
        "tag": args.tag, "runs": args.runs,
        "SIS_raw_mean": round(statistics.mean(raw_sims), 4),
        "SIS_raw_std": round(statistics.stdev(raw_sims), 4) if args.runs > 1 else 0,
        "SIS_adv_mean": round(statistics.mean(adv_sims), 4),
        "SIS_adv_std": round(statistics.stdev(adv_sims), 4) if args.runs > 1 else 0,
        "drop_mean": round(statistics.mean(drops), 4),
        "drop_std": round(statistics.stdev(drops), 4) if args.runs > 1 else 0,
        "singles": drops,
    }
    (exp / "variance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
