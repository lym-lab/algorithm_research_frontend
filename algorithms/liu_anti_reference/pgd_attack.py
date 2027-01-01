"""PGD 攻击脚本（论文 §4.4 Anti-Reference-PGD）。

用法：
  python pgd_attack.py --config configs/default.yaml [--iters 300]
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from src.attack import Attack
from src.data_synth import SyntheticFaceDataset
from src.pgd import pgd_attack
from src.proxies import build_default_modules
from src.targets.tiny_sd import TinySDTarget


def load_target(cfg):
    import os
    # 国内网络环境：优先镜像；缓存已热时自动离线复用
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler

    class Pipe:
        pass

    repo = cfg["target"]["repo"]
    pipe = Pipe()
    pipe.vae = AutoencoderKL.from_pretrained(repo, subfolder="vae")
    pipe.unet = UNet2DConditionModel.from_pretrained(repo, subfolder="unet")
    pipe.scheduler = DDPMScheduler.from_pretrained(repo,
                                                   subfolder="scheduler")
    return TinySDTarget(pipe)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--n-images", type=int, default=4)
    p.add_argument("--out", default="outputs")
    p.add_argument("--harsh", action="store_true",
                   help="优化链路加入社交平台强压缩增强（加分项改进方案），"
                        "输出 protected_harsh_*.pt")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])

    target = load_target(cfg)
    cond_modules = build_default_modules(cfg["attack"]["token_dim"])
    attack = Attack(target, cond_modules, cfg["loss_pgd"], device,
                    augment=cfg["attack"]["augment"],
                    t_range=tuple(cfg["attack"]["t_range"]),
                    harsh=args.harsh)

    img_size = cfg["data"]["img_size"]
    ds = SyntheticFaceDataset(args.n_images, img_size, seed=123)
    pgd_cfg = cfg["pgd"]
    iters = args.iters or pgd_cfg["iters"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    prefix = "protected_harsh_" if args.harsh else "protected_"

    for idx in range(len(ds)):
        image = ds[idx].unsqueeze(0).to(device)
        t0 = time.time()
        I_adv, hist = pgd_attack(
            image,
            lambda x: attack.loss_fn(x, image),
            eps_bound=pgd_cfg["eps_bound"],
            alpha=pgd_cfg["alpha"], iters=iters, verbose_every=0)
        cost = time.time() - t0
        torch.save({"image": image.detach().cpu(),
                    "I_adv": I_adv.detach().cpu()},
                   out_dir / f"{prefix}{idx}.pt")
        results.append({"idx": idx, "time_s": round(cost, 2),
                        "final": hist[-1] if hist else {}})
        print(f"[{idx}] PGD {iters} 迭代完成，耗时 {cost:.1f}s")

    log = out_dir / ("pgd_harsh_log.json" if args.harsh else "pgd_log.json")
    json.dump(results, open(log, "w"), indent=2)
    print(f"保护图已保存至 {out_dir}（{prefix}*）")


if __name__ == "__main__":
    main()
