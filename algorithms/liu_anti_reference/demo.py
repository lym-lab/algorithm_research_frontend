"""可视化 demo：保护图、残差、攻击前后重构对比。

生成 outputs/demo/：
  demo_protection.png   原图 / 保护图 / 残差（放大）x 2 个样本
  demo_attack.png       干净图重构 vs 保护图重构（生成偏差）对比
  demo_robust.png       各变换后的攻击效果柱状图

用法：python demo.py --config configs/default.yaml
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from pgd_attack import load_target


def to_np(t):
    return np.clip(t.squeeze(0).detach().permute(1, 2, 0).cpu().numpy(), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="outputs/demo")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = load_target(cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = torch.tensor([cfg["eval"]["t_recon"]], device=device)

    pairs = []
    for f in sorted(Path("outputs").glob("protected_*.pt"))[:2]:
        pairs.append(torch.load(f, map_location=device, weights_only=False))

    # ---- 图 1：原图 / 保护图 / 残差 ----
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for row, pair in enumerate(pairs):
        image, I_adv = pair["image"].to(device), pair["I_adv"].to(device)
        res = (I_adv - image).abs()
        res = res / max(res.max().item(), 1e-8)
        for col, (arr, title) in enumerate([
                (to_np(image), "Original"),
                (to_np(I_adv), "Protected (I_adv)"),
                (to_np(res), "Residual (amplified)")]):
            axes[row, col].imshow(arr)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "demo_protection.png", dpi=150)
    plt.close(fig)

    # ---- 图 2：重构偏差（攻击效果）----
    with torch.no_grad():
        fig, axes = plt.subplots(len(pairs), 3, figsize=(12, 4 * len(pairs)))
        for row, pair in enumerate(pairs):
            image, I_adv = pair["image"].to(device), pair["I_adv"].to(device)
            clean, _ = target.reconstruct(image, t)
            adv, _ = target.reconstruct(I_adv, t)
            diff = (clean - adv).abs()
            diff = diff / max(diff.max().item(), 1e-8)
            show = [(to_np(target.decode(clean)), "Gen(clean ref)"),
                    (to_np(target.decode(adv)), "Gen(protected ref)"),
                    (to_np(diff), "Deviation (amplified)")]
            for col, (arr, title) in enumerate(show):
                axes[row, col].imshow(arr)
                axes[row, col].set_title(title)
                axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "demo_attack.png", dpi=150)
    plt.close(fig)

    # ---- 图 3：鲁棒性柱状图 ----
    ev = json.load(open("outputs/eval_results.json"))
    if ev["pgd"]:
        keys = ["feat_dist", "robust_jpeg", "robust_crop",
                "robust_noise", "robust_color"]
        labels = ["no transform", "JPEG", "crop/resize",
                  "Gaussian noise", "color jitter"]
        vals = [np.mean([r[k] for r in ev["pgd"]]) for k in keys]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(labels, vals, color="steelblue")
        ax.set_ylabel("Feature distance (attack effect)")
        ax.set_title("Attack robustness under image transformations")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "demo_robust.png", dpi=150)
        plt.close(fig)

    print(f"demo 输出已保存至 {out_dir}")


if __name__ == "__main__":
    import json
    main()
