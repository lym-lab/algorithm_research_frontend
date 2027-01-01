"""条件模块代理（论文 §4.1 / §4.5）。

论文用 4 个真实条件模块作为攻击目标：IP-Adapter（Adapter 路线）
与 Reference-only / MagicAnimate / EchoMimic 的 ReferenceNet
（ReferenceNet 路线）。真实模块需 SD1.5 + 各社区权重，CPU 无法承载。
本模块按两条路线的**机理**实现轻量代理：

- Adapter 路线：参考图经图像编码器提取特征，生成视觉 token 注入
  UNet 的交叉注意力 → MockIPAdapter 输出 encoder_hidden_states。
- ReferenceNet 路线：参考图经与 UNet 同构的网络提取特征，注入
  UNet 的自注意力 → MockReferenceNet 用与目标 UNet 相同深度的
  轻量卷积塔提取多尺度特征，拼成 token 注入交叉注意力（演示尺度下
  以统一注入接口近似，机制差异在报告中说明）。

两者都输出 token 序列 c，供目标模型计算 L_con_adv。
§4.5 灰盒迁移的白盒代理思想同源：攻击与目标结构相似、隐空间相近的
代理模型，即可迁移到黑盒模型。
"""

import torch
import torch.nn as nn


class ConvTower(nn.Module):
    """轻量图像特征塔：模拟 CLIP 图像编码器 / ReferenceNet 的特征提取。"""

    def __init__(self, in_ch=3, widths=(32, 64, 128), token_dim=128):
        super().__init__()
        blocks = []
        ch = in_ch
        self.pool = nn.MaxPool2d(2)
        for w in widths:
            blocks += [nn.Conv2d(ch, w, 3, padding=1), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1), nn.ReLU(inplace=True)]
            ch = w
        self.blocks = nn.ModuleList(blocks)
        self.proj = nn.Conv2d(widths[-1], token_dim, 1)

    def forward(self, x):
        h = x
        n_stage = len(self.blocks) // 4
        for s in range(n_stage):
            for lyr in self.blocks[s * 4:(s + 1) * 4]:
                h = lyr(h)
            if s < n_stage - 1:
                h = self.pool(h)
        h = self.proj(h)                       # (B,token_dim,h,w)
        return h.flatten(2).transpose(1, 2)    # (B,N,token_dim) token 序列


class MockIPAdapter(nn.Module):
    """Adapter 路线代理：图像编码器 + 投影 → 视觉 token。"""

    def __init__(self, token_dim=128):
        super().__init__()
        self.encoder = ConvTower(token_dim=token_dim)

    def forward(self, image):
        return self.encoder(image)


class MockReferenceNet(nn.Module):
    """ReferenceNet 路线代理：与去噪 UNet 平行的特征塔（结构同构）。"""

    def __init__(self, token_dim=128, flavor="reference-only"):
        super().__init__()
        self.flavor = flavor  # reference-only / magicanimate / echomimic
        self.encoder = ConvTower(widths=(48, 96, 192), token_dim=token_dim)

    def forward(self, image):
        return self.encoder(image)


def build_default_modules(token_dim=128):
    """论文联合攻击的 4 个条件模块。"""
    return [
        MockIPAdapter(token_dim),
        MockReferenceNet(token_dim, "reference-only"),
        MockReferenceNet(token_dim, "magicanimate"),
        MockReferenceNet(token_dim, "echomimic"),
    ]
