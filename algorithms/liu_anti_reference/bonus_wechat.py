"""加分项实验：真实社交平台二次压缩对保护效果的影响。

背景：论文鲁棒性实验只覆盖 q>=70 的温和压缩。实际用户照片经微信等
平台发送时会被低质量 JPEG 二次压缩，多次转发还会反复压缩。
本脚本分三部分（对应加分规则四层）：

A. 发现问题：用真实 PIL JPEG（非可微近似）模拟平台压缩，测保护效果
   是否在强压缩/多次压缩下失效；
B. 实验证明：4 张图 x 6 种压缩条件，控制变量定量对比 PGD 与 ANE；
   同时测噪声残差在压缩前后的相关系数，定位失效原因（高频噪声被
   JPEG 量化抹除）；
C. 解决方案验证：读取 outputs/protected_harsh_*.pt（由
   pgd_attack.py --harsh 生成，优化链路中加入强压缩增强），
   在相同微信压缩条件下对比原 PGD 的保持率。

用法：
  ../CMW_SAVF/.venv/Scripts/python.exe bonus_wechat.py            # A+B
  ../CMW_SAVF/.venv/Scripts/python.exe bonus_wechat.py --solution # C
"""

import argparse
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from pgd_attack import load_target
from src.ane import AdversarialNoiseEncoder

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def real_jpeg(x, quality):
    """真实 JPEG 压缩（PIL），输入输出均为 (1,3,H,W) 的 [0,1] 张量。"""
    arr = (x[0].detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy()
           * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    back = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(back).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def wechat_sim(x, quality=50, times=1, resize=None):
    """模拟微信式压缩：可选缩放 + 真实 JPEG，可多次转发。"""
    for _ in range(times):
        if resize is not None:
            h, w = x.shape[2:]
            x = torch.nn.functional.interpolate(
                x, size=(int(h * resize), int(w * resize)),
                mode="bilinear", align_corners=False)
        x = real_jpeg(x, quality)
        if resize is not None:
            x = torch.nn.functional.interpolate(
                x, size=(h, w), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


def noise_survival(image, I_adv, transformed):
    """压缩前后噪声残差的相关系数：1=噪声完好，0=噪声被完全抹掉。"""
    n0 = (I_adv - image).flatten()
    # 变换是无参考的，用 变换(I_adv)-变换(image) 估计存活下来的噪声
    n1 = (transformed - wechat_sim(image, **COND_KW)).flatten()
    c = torch.nn.functional.cosine_similarity(n0.unsqueeze(0),
                                              n1.unsqueeze(0)).item()
    return c


@torch.no_grad()
def feat_dist(target, image, I_adv, t):
    x0c, _ = target.reconstruct(image, t)
    x0a, _ = target.reconstruct(I_adv, t)
    cos = torch.nn.functional.cosine_similarity(
        x0c.flatten(1), x0a.flatten(1)).mean().item()
    return 1 - cos


CONDS = [
    ("无变换", None),
    ("JPEG q=70", dict(quality=70, times=1)),
    ("JPEG q=50（微信压缩）", dict(quality=50, times=1)),
    ("q=50 转发 2 次", dict(quality=50, times=2)),
    ("q=50 转发 3 次", dict(quality=50, times=3)),
    ("缩放 75% + q=50", dict(quality=50, times=1, resize=0.75)),
    ("JPEG q=30", dict(quality=30, times=1)),
]
COND_KW = dict(quality=50, times=1)  # noise_survival 用


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--solution", action="store_true",
                   help="评估 --harsh 方案的保护图")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    target = load_target(cfg)
    img_size = cfg["data"]["img_size"]
    t = torch.tensor([cfg["eval"]["t_recon"]])

    out = {"pgd": {}, "ane": {}, "harsh": {}, "noise_survival": {}}

    # 加载 ANE
    a = cfg["ane"]
    ane = AdversarialNoiseEncoder(img_size, a["patch"], a["dim"],
                                  a["depth"], a["heads"], a["noise_scale"])
    ane.load_state_dict(torch.load("outputs/ane.pt", map_location="cpu",
                                   weights_only=False)["model"])
    ane.eval()

    files = sorted(Path("outputs").glob("protected_[0-9].pt"))
    harsh_files = sorted(Path("outputs").glob("protected_harsh_*.pt"))

    for f in files:
        idx = f.stem.split("_")[1]
        pair = torch.load(f, map_location="cpu", weights_only=False)
        image, I_adv = pair["image"], pair["I_adv"]
        with torch.no_grad():
            I_ane = (image + ane(image)).clamp(0, 1)

        for label, kw in CONDS:
            kw = kw or {}
            fd_pgd = feat_dist(target, image, wechat_sim(I_adv, **kw), t)
            fd_ane = feat_dist(target, image, wechat_sim(I_ane, **kw), t)
            out["pgd"].setdefault(label, []).append(fd_pgd)
            out["ane"].setdefault(label, []).append(fd_ane)
        # 噪声存活率（q=50 单次）
        trans = wechat_sim(I_adv, **COND_KW)
        out["noise_survival"].setdefault("q50", []).append(
            noise_survival(image, I_adv, trans))
        print(f"[{idx}] 完成 7 种条件评估")

    if args.solution:
        for f in harsh_files:
            pair = torch.load(f, map_location="cpu", weights_only=False)
            image, I_adv = pair["image"], pair["I_adv"]
            for label, kw in CONDS:
                kw = kw or {}
                fd = feat_dist(target, image, wechat_sim(I_adv, **kw), t)
                out["harsh"].setdefault(label, []).append(fd)
            trans = wechat_sim(I_adv, **COND_KW)
            out["noise_survival"].setdefault("harsh_q50", []).append(
                noise_survival(image, I_adv, trans))
            print(f"[{f.stem}] 方案图评估完成")

    # 汇总
    summary = {}
    for mode in ["pgd", "ane", "harsh"]:
        if out[mode]:
            summary[mode] = {k: round(float(np.mean(v)), 4)
                             for k, v in out[mode].items()}
    if out["noise_survival"]:
        summary["noise_survival_q50"] = round(
            float(np.mean(out["noise_survival"]["q50"])), 4)
        if out["noise_survival"].get("harsh_q50"):
            summary["noise_survival_harsh_q50"] = round(
                float(np.mean(out["noise_survival"]["harsh_q50"])), 4)
    json.dump(summary, open("outputs/bonus_wechat.json", "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 画图：左 = 各压缩条件下 featDist；右 = 噪声存活率对比
    labels = [c[0] for c in CONDS]
    x = np.arange(len(labels))
    n_modes = 2 + (1 if out["harsh"] else 0)
    width = 0.8 / n_modes
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.6),
                                  gridspec_kw={"width_ratios": [2.2, 1]})
    series = [("PGD（原方案）", "pgd", "steelblue"),
              ("ANE（原方案）", "ane", "seagreen")]
    if out["harsh"]:
        series.append(("PGD+强压缩增强（改进）", "harsh", "indianred"))
    for i, (name, key, color) in enumerate(series):
        vals = [np.mean(out[key][l]) for l in labels]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=name, color=color)
        for xi, v in zip(x + i * width - 0.4 + width / 2, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.text(0, 0.51, " featDist=0.5（有效防御参考线）",
            fontsize=8, color="gray", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("攻击特征距离 featDist（越高防御越有效）")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("(a) 各压缩条件下的防御效果")

    surv = [np.mean(out["noise_survival"]["q50"])]
    names = ["PGD（原方案）"]
    colors = ["steelblue"]
    if out["noise_survival"].get("harsh_q50"):
        surv.append(np.mean(out["noise_survival"]["harsh_q50"]))
        names.append("PGD+强压缩增强（改进）")
        colors.append("indianred")
    bars = ax2.bar(names, surv, color=colors, width=0.5)
    for b, v in zip(bars, surv):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                 ha="center", fontsize=10)
    ax2.set_ylabel("噪声存活率（q=50 压缩后）")
    ax2.set_ylim(0, max(surv) * 1.35)
    ax2.set_title("(b) 噪声存活率：失效机理与改进")
    ax2.tick_params(axis="x", labelsize=8)

    fig.suptitle("社交平台二次压缩对 Anti-Reference 保护效果的影响")
    fig.tight_layout()
    fig.savefig("outputs/demo/bonus_wechat.png", dpi=150)
    print("图已保存 outputs/demo/bonus_wechat.png")


if __name__ == "__main__":
    main()
