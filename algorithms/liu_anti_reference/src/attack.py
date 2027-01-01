"""Anti-Reference 攻击编排：统一损失 + 可微增强 + 条件模块。

为 PGD 优化与 ANE 训练提供统一的 loss_fn：
给定 I_adv，随机采样增强变换与时间步 t，计算 L_total（公式 5）。
"""

import torch

from .augment import random_augment, harsh_augment
from .losses import AntiReferenceLoss


class Attack:
    def __init__(self, target, cond_modules, loss_cfg, device="cpu",
                 augment=True, t_range=(0, 1000), harsh=False):
        self.target = target
        self.cond_modules = [m.to(device).eval() for m in cond_modules]
        self.criterion = AntiReferenceLoss(**loss_cfg).to(device)
        self.device = device
        self.augment = augment
        self.harsh = harsh
        self.t_range = t_range

    def loss_fn(self, I_adv, I_ref):
        """I_adv: 被保护图（带梯度链）；I_ref: 原图（L_reg 用）。"""
        if not self.augment:
            x_in = I_adv
        elif self.harsh:
            x_in = harsh_augment(I_adv)
        else:
            x_in = random_augment(I_adv)
        x0 = self.target.encode(x_in)
        t = torch.randint(self.t_range[0], self.t_range[1], (1,),
                          device=self.device)
        # 校准 scheduler 索引
        t = t.clamp(0, len(self.target.scheduler.alphas_cumprod) - 1)
        x_t, eps = self.target.add_noise(x0, t)
        eps_uncond = self.target.predict(x_t, t)
        eps_conds = []
        for m in self.cond_modules:
            tokens = m(x_in)
            eps_conds.append(self.target.predict(x_t, t, tokens))
        return self.criterion(eps, eps_uncond, eps_conds, I_ref, I_adv)
