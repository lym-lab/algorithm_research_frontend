"""视频录制用现场演示：30 秒内完整展示 ANE 保护 → 攻击效果 → 鲁棒性。

用法（在 AntiReference 目录下）：
  ../CMW_SAVF/.venv/Scripts/python.exe live_demo.py [--seed 7]

展示流程：
  1. 随机生成一张全新的合成人脸样图片（此前 PGD/ANE 都没见过）；
  2. ANE 一次前向加噪，打印耗时与 PSNR（不可见性）；
  3. 干净 vs 保护参考的一步重构对比（t=400），打印 MSE / featDist（攻击效果）；
  4. 对保护图做 JPEG 压缩再测一次（鲁棒性）；
  5. 保存三联图 outputs/live_result.png。
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from src.ane import AdversarialNoiseEncoder
from src.augment import diff_jpeg
from src.data_synth import SyntheticFaceDataset
from pgd_attack import load_target

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/default.yaml")
p.add_argument("--seed", type=int, default=2026)
args = p.parse_args()

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
img_size = cfg["data"]["img_size"]

print("=" * 56)
print("Anti-Reference 现场演示：ANE 即时保护")
print("=" * 56)

print("\n[1/4] 加载目标扩散模型与 ANE 编码器 ...")
t0 = time.time()
target = load_target(cfg)
a = cfg["ane"]
ane = AdversarialNoiseEncoder(img_size, a["patch"], a["dim"],
                              a["depth"], a["heads"], a["noise_scale"])
ane.load_state_dict(torch.load("outputs/ane.pt", map_location="cpu",
                               weights_only=False)["model"])
ane.eval()
print(f"      完成（{time.time()-t0:.1f}s）")

print(f"\n[2/4] 生成一张全新测试图片（seed={args.seed}，此前未参与训练）")
img = SyntheticFaceDataset(1, img_size, seed=args.seed)[0].unsqueeze(0)

print("\n[3/4] ANE 一次前向生成对抗噪声 ...")
t0 = time.time()
with torch.no_grad():
    noise = ane(img)
    I_adv = (img + noise).clamp(0, 1)
cost = time.time() - t0
mse_n = ((img - I_adv) ** 2).mean().item()
psnr = 10 * torch.log10(torch.tensor(1.0 / max(mse_n, 1e-12))).item()
print(f"      加噪耗时: {cost*1000:.0f} ms（PGD 需约 536 s）")
print(f"      不可见性: PSNR = {psnr:.2f} dB，噪声 l∞ = {noise.abs().max():.4f}")

print("\n[4/4] 模拟攻击者：干净 vs 保护参考的一步重构（t=400）")
t = torch.tensor([cfg["eval"]["t_recon"]])
with torch.no_grad():
    x0_clean, _ = target.reconstruct(img, t)
    x0_adv, _ = target.reconstruct(I_adv, t)
mse = ((x0_clean - x0_adv) ** 2).mean().item()
cos = torch.nn.functional.cosine_similarity(
    x0_clean.flatten(1), x0_adv.flatten(1)).mean().item()
print(f"      重构偏差 MSE = {mse:.3f}，特征余弦距离 = {1-cos:.4f}（越大攻击越强）")

with torch.no_grad():
    x0_jpeg, _ = target.reconstruct(diff_jpeg(I_adv, 70), t)
cos2 = torch.nn.functional.cosine_similarity(
    x0_clean.flatten(1), x0_jpeg.flatten(1)).mean().item()
print(f"      JPEG(q=70) 压缩后: 特征余弦距离 = {1-cos2:.4f}（攻击保持）")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, data, title in zip(
        axes,
        [img[0], I_adv[0], (noise[0] - noise.min()) / (noise.max() - noise.min() + 1e-8),
         (x0_adv[0] - x0_clean[0]).abs().clamp(0, 1)],
        ["全新原图", f"ANE 保护图 (PSNR {psnr:.1f}dB)",
         "噪声（放大）", f"重构偏差 (featDist {1-cos:.3f})"]):
    ax.imshow(data.permute(1, 2, 0).clamp(0, 1).numpy())
    ax.set_title(title, fontsize=11)
    ax.axis("off")
plt.tight_layout()
out = Path("outputs/live_result.png")
plt.savefig(out, dpi=150)
print(f"\n对比图已保存: {out}")
print("演示完成 ✔")
