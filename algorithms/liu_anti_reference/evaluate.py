"""评估脚本：攻击效果、不可见性、鲁棒性、耗时。

指标对应论文 Table 1-5 的 CPU 演示版：
- 攻击效果：一步重构偏差 d(Gen(I), Gen(I_adv))（像素 MSE + 特征余弦距离，
  特征距离为论文 ISM 指标的代理）；
- 不可见性：I vs I_adv 的 PSNR / SSIM（论文 Table 5 口径）；
- 鲁棒性：对 I_adv 施加 JPEG/裁剪缩放/加噪/色变后再测攻击效果；
- 耗时：PGD vs ANE 单图保护时间（论文 Table 4 口径）。

用法：python evaluate.py --config configs/default.yaml [--n 4]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.ane import AdversarialNoiseEncoder
from src.data_synth import SyntheticFaceDataset
from src.augment import (diff_color_jitter, diff_crop_resize,
                         diff_gaussian_noise, diff_jpeg)
from pgd_attack import load_target


def psnr_ssim(a, b):
    mse = ((a - b) ** 2).mean().item()
    psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m1, m2 = a.mean().item(), b.mean().item()
    v1, v2 = a.var().item(), b.var().item()
    cov = ((a - m1) * (b - m2)).mean().item()
    ssim = ((2 * m1 * m2 + c1) * (2 * cov + c2)) / \
           ((m1 ** 2 + m2 ** 2 + c1) * (v1 + v2 + c2))
    return psnr, ssim


@torch.no_grad()
def attack_effect(target, image, I_adv, t):
    """一步重构偏差：像素 MSE + 特征余弦距离（ISM 代理）。"""
    x0_hat_clean, _ = target.reconstruct(image, t)
    x0_hat_adv, _ = target.reconstruct(I_adv, t)
    mse = ((x0_hat_clean - x0_hat_adv) ** 2).mean().item()
    f1 = x0_hat_clean.flatten(1)
    f2 = x0_hat_adv.flatten(1)
    cos = torch.nn.functional.cosine_similarity(f1, f2).mean().item()
    return {"mse": mse, "feat_dist": 1 - cos}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = load_target(cfg)
    img_size = cfg["data"]["img_size"]

    out_dir = Path(args.out)
    t = torch.tensor([cfg["eval"]["t_recon"]], device=device)

    results = {"pgd": [], "ane": []}
    # ANE 模型（如已训练）
    ane = None
    ane_ckpt = out_dir / "ane.pt"
    if ane_ckpt.exists():
        cfg_ane = cfg["ane"]
        ane = AdversarialNoiseEncoder(
            img_size, cfg_ane["patch"], cfg_ane["dim"], cfg_ane["depth"],
            cfg_ane["heads"], cfg_ane["noise_scale"]).to(device)
        ane.load_state_dict(
            torch.load(ane_ckpt, map_location=device,
                       weights_only=False)["model"])
        ane.eval()

    ds = SyntheticFaceDataset(args.n, img_size, seed=123)
    for idx in range(args.n):
        ck = out_dir / f"protected_{idx}.pt"
        if not ck.exists():
            continue
        pair = torch.load(ck, map_location=device, weights_only=False)
        image, I_adv = pair["image"].to(device), pair["I_adv"].to(device)
        psnr, ssim = psnr_ssim(image, I_adv)
        eff = attack_effect(target, image, I_adv, t)
        entry = {"idx": idx, "psnr": psnr, "ssim": ssim, **eff}
        # 鲁棒性：各变换后的攻击效果保持率
        for name, fn in [("jpeg", lambda x: diff_jpeg(x, 70)),
                         ("crop", diff_crop_resize),
                         ("noise", diff_gaussian_noise),
                         ("color", diff_color_jitter)]:
            eff_t = attack_effect(target, image, fn(I_adv), t)
            entry[f"robust_{name}"] = eff_t["feat_dist"]
        results["pgd"].append(entry)
        print(f"[PGD {idx}] PSNR={psnr:.2f} SSIM={ssim:.3f} "
              f"MSE={eff['mse']:.4f} featDist={eff['feat_dist']:.4f}")

        if ane is not None:
            import time
            t0 = time.time()
            with torch.no_grad():
                noise = ane(image)
                I_adv_ane = (image + noise).clamp(0, 1)
            cost = time.time() - t0
            psnr2, ssim2 = psnr_ssim(image, I_adv_ane)
            eff2 = attack_effect(target, image, I_adv_ane, t)
            results["ane"].append({"idx": idx, "time_s": cost,
                                   "psnr": psnr2, "ssim": ssim2, **eff2})
            print(f"[ANE {idx}] 耗时={cost:.2f}s PSNR={psnr2:.2f} "
                  f"MSE={eff2['mse']:.4f} featDist={eff2['feat_dist']:.4f}")

    json.dump(results, open(out_dir / "eval_results.json", "w"), indent=2)

    def avg(rows, k):
        return float(np.mean([r[k] for r in rows])) if rows else None

    print("\n===== 汇总 =====")
    for mode in ["pgd", "ane"]:
        rows = results[mode]
        if not rows:
            continue
        line = {k: round(avg(rows, k), 4) for k in
                ["psnr", "ssim", "mse", "feat_dist"]}
        print(f"[{mode.upper()}] {line}")
        if mode == "pgd":
            rob = {k: round(avg(rows, f"robust_{k}"), 4)
                   for k in ["jpeg", "crop", "noise", "color"]}
            print(f"  鲁棒性(变换后 featDist): {rob}")


if __name__ == "__main__":
    main()
