"""对抗噪声编码器 ANE（论文 §4.2）。

基于 ViT（论文用 DiT-S/8 相同架构）：12 层 Transformer、隐藏维 384、
6 个注意力头、8×8 patch。单张图一次前向即可输出与图像同尺寸的
像素域对抗噪声（论文 Table 4：ANE 仅需 0.21s GPU / 1.05s CPU，
比 PGD 快约千倍）。
"""

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch=8, in_ch=3, dim=384):
        super().__init__()
        self.n = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, dim, patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                     # (B,dim,H/8,W/8)
        return x.flatten(2).transpose(1, 2)  # (B,N,dim)


class TransformerBlock(nn.Module):
    def __init__(self, dim=384, heads=6, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class AdversarialNoiseEncoder(nn.Module):
    """输出与输入同尺寸的对抗噪声（经 scale 限制幅度）。"""

    def __init__(self, img_size=128, patch=8, dim=384, depth=12, heads=6,
                 noise_scale=0.05):
        super().__init__()
        self.img_size, self.patch = img_size, patch
        self.noise_scale = noise_scale
        self.embed = PatchEmbed(img_size, patch, 3, dim)
        self.pos = nn.Parameter(torch.zeros(1, self.embed.n, dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        n_pix = patch * patch * 3
        self.head = nn.Linear(dim, n_pix)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        h = self.embed(x) + self.pos
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.norm(h))       # (B,N,8*8*3)
        out = out.reshape(B, self.embed.n, 3, self.patch, self.patch)
        # patch 重组为整图噪声
        side = self.img_size // self.patch
        out = out.reshape(B, side, side, 3, self.patch, self.patch)
        out = out.permute(0, 3, 1, 4, 2, 5).reshape(
            B, 3, self.img_size, self.img_size)
        return torch.tanh(out) * self.noise_scale


if __name__ == "__main__":
    m = AdversarialNoiseEncoder(128)
    n = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 3, 128, 128)
    print("params=%.1fM  out=%s" % (n / 1e6, tuple(m(x).shape)))
