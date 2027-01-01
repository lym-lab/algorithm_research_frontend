"""PGD 联合优化（论文 §4.4，公式 6）。

直接对像素噪声做 PGD 优化：
    I_adv^(k+1) = Π_{I+ε}(I_adv^(k) + α · sign(∇_{I_adv} L_total))
默认参数（论文 §5.1）：α=1e-3，T=300，l∞ 约束半径 0.05（≈13/255）。
"""

import torch


def pgd_attack(image, loss_fn, eps_bound=0.05, alpha=1e-3, iters=300,
               verbose_every=50):
    """对单张图片执行 PGD 对抗噪声优化。

    image: (1,C,H,W) tensor in [0,1]
    loss_fn: 接收 I_adv 返回标量损失（已含负号，越小=攻击越强）
    返回 (I_adv, history)
    """
    noise = torch.zeros_like(image, requires_grad=True)
    history = []
    for k in range(iters):
        I_adv = (image + noise).clamp(0, 1)
        loss, parts = loss_fn(I_adv)
        grad = torch.autograd.grad(loss, noise)[0]
        with torch.no_grad():
            noise -= alpha * torch.sign(grad)     # 最小化损失=最大化攻击
            noise.clamp_(-eps_bound, eps_bound)   # l∞ 投影
        history.append(parts)
        if verbose_every and (k + 1) % verbose_every == 0:
            print(f"  [{k + 1}/{iters}] total={parts['total']:.4f}")
    I_adv = (image + noise).clamp(0, 1)
    return I_adv, history
