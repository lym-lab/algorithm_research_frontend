"""统一损失函数（论文 §4.3，公式 2-5）。

L_total = w_adv * L_adv + Σ_i w_con,i * L_con_adv,i + w_reg * L_reg

- L_adv（扩散对抗损失）：最大化噪声预测误差，负号使"最大化"转为最小化
    L_adv = -E||ε - ε_θ(x_t, t)||²
- L_con_adv（条件对抗损失）：条件模块（ReferenceNet / IP-Adapter）
  提供条件特征 c 时的预测误差
    L_con_adv = -E||ε - ε_θ(x_t, t, c)||²
- L_reg（图像正则）：MSE(I, I_adv)，约束噪声不可见
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AntiReferenceLoss(nn.Module):
    def __init__(self, w_adv=3.0, w_con=(5.0, 5.0, 2.0, 2.0), w_reg=0.0):
        """默认取论文 PGD 配置 (3, 5, 5, 2, 2, 0)；ANE 配置为
        (30, 50, 60, 30, 30, 200)。"""
        super().__init__()
        self.w_adv = w_adv
        self.w_con = list(w_con)
        self.w_reg = w_reg

    def forward(self, eps, eps_pred_uncond, eps_preds_cond, I, I_adv):
        parts = {}
        l_adv = -F.mse_loss(eps, eps_pred_uncond)
        parts["L_adv"] = l_adv.item()
        total = self.w_adv * l_adv
        for i, pred in enumerate(eps_preds_cond):
            w = self.w_con[i] if i < len(self.w_con) else 0.0
            l_con = -F.mse_loss(eps, pred)
            parts[f"L_con{i}"] = l_con.item()
            total = total + w * l_con
        if self.w_reg > 0:
            l_reg = F.mse_loss(I, I_adv)
            parts["L_reg"] = l_reg.item()
            total = total + self.w_reg * l_reg
        parts["total"] = total.item()
        return total, parts
