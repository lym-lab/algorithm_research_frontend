"""ANE 训练脚本（论文 §4.2：Anti-Reference-ANE）。

训练对抗噪声编码器：一次前向生成噪声，替代 300 步 PGD。
两阶段训练思想（论文 §4.2）：
  阶段 1：固定条件模块与去噪 UNet，快速找到有效攻击策略；
  阶段 2：每 switch_every 步随机扰动条件模块权重 / 切换目标配置，
          防止 ANE 陷入针对特定漏洞的"投机"噪声模式。

用法：
  python train_ane.py --config configs/default.yaml [--steps 500]
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.ane import AdversarialNoiseEncoder
from src.attack import Attack
from src.data_synth import SyntheticFaceDataset
from src.proxies import build_default_modules
from pgd_attack import load_target


def perturb_modules(modules, scale=0.05):
    """阶段 2：对条件模块权重做小幅随机扰动（模拟切换定制化模型）。"""
    with torch.no_grad():
        for m in modules:
            for p in m.parameters():
                p.add_(scale * p.std() * torch.randn_like(p) * 0.1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])

    target = load_target(cfg)
    cond_modules = build_default_modules(cfg["attack"]["token_dim"])
    attack = Attack(target, cond_modules, cfg["loss_ane"], device,
                    augment=cfg["attack"]["augment"],
                    t_range=tuple(cfg["attack"]["t_range"]))

    img_size = cfg["data"]["img_size"]
    ane_cfg = cfg["ane"]
    model = AdversarialNoiseEncoder(
        img_size, patch=ane_cfg["patch"], dim=ane_cfg["dim"],
        depth=ane_cfg["depth"], heads=ane_cfg["heads"],
        noise_scale=ane_cfg["noise_scale"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=ane_cfg["lr"])

    ds = SyntheticFaceDataset(cfg["data"]["n_samples"], img_size,
                              seed=cfg["seed"])
    loader = DataLoader(ds, batch_size=ane_cfg["batch_size"], shuffle=True,
                        drop_last=True)

    steps = args.steps or ane_cfg["steps"]
    switch_every = ane_cfg["switch_every"]
    log_every = ane_cfg["log_every"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, it, t0 = [], 0, time.time()
    print(f"设备: {device} | 训练步数: {steps}")

    model.train()
    while it < steps:
        for image in loader:
            if it >= steps:
                break
            image = image.to(device)
            noise = model(image)
            I_adv = (image + noise).clamp(0, 1)
            loss, parts = attack.loss_fn(I_adv, image)
            opt.zero_grad()
            loss.backward()
            opt.step()

            it += 1
            history.append(parts)
            if it % switch_every == 0:
                perturb_modules(cond_modules)   # 阶段 2 思想
            if it % log_every == 0:
                msg = " ".join(f"{k}={v:.3f}" for k, v in parts.items())
                print(f"[{it}/{steps}] {msg} | "
                      f"{(time.time()-t0)/it:.2f}s/it")

    ckpt = out_dir / "ane.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt)
    json.dump(history, open(out_dir / "ane_log.json", "w"))
    print(f"ANE 已保存至 {ckpt}")


if __name__ == "__main__":
    main()
