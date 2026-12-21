"""A040 批量评测：嵌入 → 施加多种攻击 → 复检，产出指标表和图。

对应评分里的"实验结果验证"和"案例可视化与结果分析"。走的是和服务层完全相同的
嵌入/检测代码，所以这里跑出来的数字就是前端接口会给出的数字。

用法：
    python server/eval_a040.py --audio_dir data/test --out results/a040_eval

产出：
    scores.csv    每条音频 × 每种攻击的 clean / marked / attacked 分数
    summary.csv   每种攻击的存活率、平均余量下降、平均 SNR
    survival.png  存活率柱状图
    margins.png   各攻击下的余量分布
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service, available_attacks, available_views, lm  # noqa: E402
from common import load_audio_any, snr_db  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out", default="results/a040_eval")
    ap.add_argument("--view", default="snac_24")
    ap.add_argument("--attacks", nargs="+",
                    default=["none", "gaussian", "amplitude", "lowpass", "resample",
                             "snac_24", "snac_32", "snac_44"])
    ap.add_argument("--target_sdr", type=float, default=42.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 表示用整条音频")
    args = ap.parse_args()

    views, attacks_all = available_views(), available_attacks()
    if args.view not in views:
        print(f"视图 {args.view} 不可用：{views}", file=sys.stderr)
        return 2
    attacks = [a for a in args.attacks if a in attacks_all]
    missing = [a for a in args.attacks if a not in attacks_all]
    if missing:
        print(f"跳过不可用的攻击：{missing}")

    files = lm.list_audio_files(args.audio_dir, recursive=True)
    if not files:
        print(f"{args.audio_dir} 里没有音频", file=sys.stderr)
        return 2
    print(f"{len(files)} 条音频 × {len(attacks)} 种攻击，视图 {args.view}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    svc = A040Service()
    wm = svc.get_model(args.view, "cluster", 1.5, 1.5, args.steps, args.target_sdr)
    attackers = {a: (lm.make_attack(a, svc.device) if a != "none" else None) for a in attacks}

    rows = []
    t0 = time.time()
    for idx, path in enumerate(files, 1):
        wav, sr = load_audio_any(Path(path))
        if args.seconds > 0:
            wav = wav[:, : int(sr * args.seconds)]
        try:
            marked, _ = wm.embed(wav, sr)
        except Exception as exc:
            print(f"  [{idx}/{len(files)}] 跳过 {Path(path).name}: {type(exc).__name__}: {exc}")
            continue
        marked_sr = int(wm.wm_sr)

        clean_m = wm.margins(wav, sr)
        marked_m = wm.margins(marked, marked_sr)
        clean_score = float(np.median(list(clean_m.values())))
        marked_score = float(np.median(list(marked_m.values())))
        snr = snr_db(lm.resample(wav, sr, marked_sr), marked)

        line = f"  [{idx}/{len(files)}] {Path(path).name[:28]:<28} clean={clean_score:+.2f} marked={marked_score:+.2f}"
        for a in attacks:
            if a == "none":
                att_score = marked_score
            else:
                attacked = attackers[a](marked, marked_sr)
                att_score = float(np.median(list(wm.margins(attacked, marked_sr).values())))
            rows.append({
                "file": Path(path).name,
                "attack": a,
                "clean_score": round(clean_score, 6),
                "marked_score": round(marked_score, 6),
                "attacked_score": round(att_score, 6),
                "clean_detected": clean_score > 0,
                "marked_detected": marked_score > 0,
                "attacked_detected": att_score > 0,
                "margin_drop": round(marked_score - att_score, 6),
                "snr_db": None if snr is None else round(snr, 3),
            })
            if a != "none":
                line += f" {a}={att_score:+.2f}"
        print(line)

    if not rows:
        print("没有成功处理任何音频", file=sys.stderr)
        return 1

    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 汇总
    by_attack = defaultdict(list)
    for r in rows:
        by_attack[r["attack"]].append(r)

    summary = []
    for a in attacks:
        rs = by_attack.get(a, [])
        if not rs:
            continue
        summary.append({
            "attack": a,
            "n": len(rs),
            "survival_rate": round(sum(r["attacked_detected"] for r in rs) / len(rs), 4),
            "false_positive_rate": round(sum(r["clean_detected"] for r in rs) / len(rs), 4),
            "mean_marked_score": round(float(np.mean([r["marked_score"] for r in rs])), 4),
            "mean_attacked_score": round(float(np.mean([r["attacked_score"] for r in rs])), 4),
            "mean_margin_drop": round(float(np.mean([r["margin_drop"] for r in rs])), 4),
            "mean_snr_db": round(float(np.mean([r["snr_db"] for r in rs if r["snr_db"] is not None])), 3),
        })

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n=== 汇总 ===")
    print(f"{'attack':<12}{'n':>4}{'存活率':>9}{'误判率':>9}{'余量下降':>10}{'SNR/dB':>9}")
    for s in summary:
        print(f"{s['attack']:<12}{s['n']:>4}{s['survival_rate']:>9.3f}{s['false_positive_rate']:>9.3f}"
              f"{s['mean_margin_drop']:>10.3f}{s['mean_snr_db']:>9.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [s["attack"] for s in summary]
        surv = [s["survival_rate"] for s in summary]
        drops = [s["mean_margin_drop"] for s in summary]

        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(names, surv, color="#3b6ea5")
        ax.axhline(1.0, color="#999999", lw=0.8, ls="--")
        ax.set_ylabel("survival rate")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"Latent-Mark ({args.view}) survival after each attack")
        for i, v in enumerate(surv):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "survival.png", dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(names, drops, color="#c0603a")
        ax.set_ylabel("mean margin drop (sigma)")
        ax.set_title(f"Latent-Mark ({args.view}) margin loss after each attack")
        for i, v in enumerate(drops):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "margins.png", dpi=140)
        plt.close(fig)
        print(f"\n图已写入 {out}/survival.png 与 {out}/margins.png")
    except Exception as exc:
        print(f"画图失败（不影响数据）：{type(exc).__name__}: {exc}")

    print(f"耗时 {time.time() - t0:.1f}s，结果目录 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
