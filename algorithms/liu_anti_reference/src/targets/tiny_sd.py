"""目标扩散模型封装（论文 §4.1 的 Denoising UNet）。

论文使用预训练 SD1.5 UNet。CPU 演示使用 diffusers 官方测试用
tiny-stable-diffusion（结构相同、权重规模小），接口保持一致：

- latent 编码：VAE encode(I_adv)
- 前向加噪：x_t = sqrt(α̅)x0 + sqrt(1-α̅)ε（DDPM 前向过程）
- 噪声预测：ε_θ(x_t, t) 与 ε_θ(x_t, t, c)
  （无条件 / 条件 token 两种，分别对应 L_adv 与 L_con_adv）
- 去噪重构（评估攻击效果）：从 x_t 做 K 步 DDIM 式一步重构 x0̂，
  对比干净图与保护图的生成偏差 d(Gen(I), Gen(I_adv))
"""

import torch


class TinySDTarget:
    def __init__(self, pipe, device="cpu"):
        self.pipe = pipe
        self.device = device
        self.vae = pipe.vae.to(device).eval()
        self.unet = pipe.unet.to(device).eval()
        self.scheduler = pipe.scheduler
        for p in list(self.vae.parameters()) + list(self.unet.parameters()):
            p.requires_grad_(False)

    # ---------- latent 与加噪 ----------
    def encode(self, image):
        """image (B,3,H,W) in [0,1] -> latent x0。保持梯度链。"""
        x = image * 2 - 1
        latent = self.vae.encode(x).latent_dist.mean
        return latent * self.vae.config.scaling_factor

    def add_noise(self, x0, t):
        eps = torch.randn_like(x0)
        x_t = self.scheduler.add_noise(x0, eps, t)
        return x_t, eps

    # ---------- 噪声预测 ----------
    def predict(self, x_t, t, cond_tokens=None):
        if cond_tokens is None:
            # 无条件预测（对应 L_adv）：零 token 等价空条件
            dim = self.unet.config.cross_attention_dim
            cond_tokens = torch.zeros(x_t.shape[0], 1, dim,
                                      device=x_t.device, dtype=x_t.dtype)
        out = self.unet(x_t, t, encoder_hidden_states=cond_tokens)
        return out.sample if hasattr(out, "sample") else out[0]

    # ---------- 一步重构（评估用） ----------
    def reconstruct(self, image, t):
        """从干净图 / 保护图出发加噪到 t，再用各自预测做一步重构，
        返回 (x0_hat, eps_pred)。用于衡量攻击导致的生成偏差。"""
        x0 = self.encode(image)
        x_t, eps = self.add_noise(x0, t)
        with torch.no_grad():
            eps_pred = self.predict(x_t, t)
        alpha_bar = self.scheduler.alphas_cumprod[t.to(self.device)]
        x0_hat = (x_t - (1 - alpha_bar) ** 0.5 * eps_pred) / \
                 (alpha_bar ** 0.5)
        return x0_hat, eps_pred

    def decode(self, latent):
        img = self.vae.decode(latent / self.vae.config.scaling_factor).sample
        return ((img + 1) / 2).clamp(0, 1)
