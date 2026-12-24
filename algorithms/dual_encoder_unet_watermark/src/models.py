"""论文第 3 节的网络结构。

对应关系：
- DualEncoderUNet  <- Fig.2 编码器（双分支 + Fusion Block + 跳连 + 残差）
- Decoder          <- Fig.3 解码器（两组 15x15 卷积 + 多尺度融合 + 逐段池化）

论文只给了卷积核尺寸，没有给通道数。所有通道数都通过参数暴露，
默认值按 CPU 可跑通的小规模设定；上 GPU 时建议放大（见 README）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .dsp import expand_bits, local_max_pool, segment_mean


class DoubleConv(nn.Module):
    """Conv3x3 + BN + LeakyReLU，重复两次。"""

    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, k, padding=p, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(cout, cout, k, padding=p, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class EncoderFusion(nn.Module):
    """编码器 Fusion Block：Concat -> 1x1 -> 并联 3/5/7 -> 求和 -> 1x1。"""

    def __init__(self, cin: int, cout: int, mid: int | None = None):
        super().__init__()
        mid = mid or cout
        self.reduce = nn.Conv2d(cin, mid, 1)
        self.branches = nn.ModuleList(
            [nn.Conv2d(mid, mid, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.expand = nn.Conv2d(mid, cout, 1)

    def forward(self, x):
        x = self.reduce(x)
        y = self.branches[0](x)
        for branch in self.branches[1:]:
            y = y + branch(x)
        return self.expand(y)


class Down(nn.Module):
    """kernel 4x3、stride (2,1)：只压缩频率维，时间分辨率保持不变。"""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            cin, cout, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)
        )

    def forward(self, x):
        return self.deconv(x)


class DualEncoderUNet(nn.Module):
    """双编码器 U-Net。输入低频幅度谱与水印图，输出残差后的低频幅度谱。

    res_scale 控制残差的相对强度，并用 tanh 饱和：
        M' = M * (1 + res_scale * tanh(head))
    论文写的是 M' = M + 残差。直接相加在低能量频点会把幅度打成负数，
    而 iSTFT 后取模会丢掉符号，水印随即不可恢复；按局部幅度缩放并饱和可以
    避免这一点，同时保持"残差相加"的形式。

    res_norm=True 时改用固定嵌入强度的参数化：先归一化到指定 RMS 再缩放。
    这样做是因为 L1 存在平凡最优解——把残差整体压到 0（等价于恒等映射），
    在解码器尚未学会时 L1 会立刻接管，编码器退化为"什么都不做"。固定 RMS
    去掉了这个方向，L1 只能决定"把扰动放在哪里"，而"放什么图案"交给比特损失。
    """

    def __init__(
        self,
        base: int = 16,
        depth: int = 4,
        res_scale: float = 0.1,
        res_norm: bool = False,
        res_rms: float = 0.08,
        res_floor: float = 0.0,
        res_floor_rel: float = 0.0,
        res_floor_global: float = 0.0,
        dual: bool = True,
        use_mass: bool = True,
    ):
        super().__init__()
        assert base % 2 == 0
        self.res_scale = res_scale
        self.res_norm = res_norm
        self.res_rms = res_rms
        self.res_floor = res_floor
        # 全局相对地板：ε = k × 这条音频的平均幅度。与绝对地板不同，它随信号整体缩放，
        # 于是"音量攻击"退化为纯粹的等比缩放——正是解码器想占便宜的那种变换。
        self.res_floor_global = res_floor_global
        # 水印写入频带上限（Hz，0=全带）。语音的能量集中在 4 kHz 以下，
        # 把扰动集中在高可靠段，理论上能改善宽带噪声下的局部信噪比。
        self.wm_band_hz = 0.0
        # 相对地板：按每帧能量自适应。绝对地板对安静段（语音）过响，
        # 会把 SNR 天花板焊死；相对地板让"响的帧多承载、静的帧少打扰"。
        self.res_floor_rel = res_floor_rel
        self.input_norm = False  # 由脚本设置；见 extract()
        self.res_log = False     # 对数域残差参数化，由脚本设置
        self.res_mode = "mul"    # "mul"=base*(1+p)；"res"=M+p*(M+floor)，p=0 为恒等
        self.dual = dual
        self.use_mass = use_mass
        # 每条分支的通道数；双支路时融合后翻倍
        self.branch_ch = [base // 2 * 2**i for i in range(depth)]
        fused = [2 * c if dual else c for c in self.branch_ch]

        self.stem = DoubleConv(2, base)
        # 单支路时把 stem 的宽度对齐到 branch_ch[0]（双支路靠 chunk 天然对齐）
        self.stem_proj = None if dual else nn.Conv2d(base, self.branch_ch[0], 1)
        n_branch = 2 if dual else 1
        self.branches = nn.ModuleList(
            [nn.ModuleList([DoubleConv(c, c) for _ in range(n_branch)]) for c in self.branch_ch]
        )
        # 消融开关：关掉 Mass 时退化为 1x1 通道混合（保留张量形状，去掉多尺度）
        self.fuse = nn.ModuleList(
            [
                (EncoderFusion(2 * c if dual else c, 2 * c if dual else c, mid=max(8, c // 2))
                 if use_mass else nn.Conv2d(2 * c if dual else c, 2 * c if dual else c, 1))
                for c in self.branch_ch
            ]
        )
        self.down = nn.ModuleList(
            [Down(fused[i], fused[i + 1]) for i in range(depth - 1)]
        )
        self.up = nn.ModuleList(
            [Up(fused[i + 1], fused[i]) for i in range(depth - 1)]
        )
        self.up_conv = nn.ModuleList(
            [DoubleConv(2 * fused[i], fused[i]) for i in range(depth - 1)]
        )
        self.head = nn.Conv2d(fused[0], 1, 3, padding=1)

    def features(self, mag_low: torch.Tensor, wm_map: torch.Tensor) -> torch.Tensor:
        x = self.stem(torch.cat([mag_low, wm_map], dim=1))
        if self.dual:
            left, right = x.chunk(2, dim=1)
        else:
            single = self.stem_proj(x)

        skips = []
        for i in range(len(self.branch_ch)):
            if self.dual:
                left = self.branches[i][0](left)
                right = self.branches[i][1](right)
                z = self.fuse[i](torch.cat([left, right], dim=1))
            else:
                single = self.branches[i][0](single)
                z = self.fuse[i](single)
            skips.append(z)
            if i < len(self.branch_ch) - 1:
                z = self.down[i](z)
                if self.dual:
                    left, right = z.chunk(2, dim=1)
                else:
                    single = z

        cur = skips[-1]
        for i in reversed(range(len(self.branch_ch) - 1)):
            cur = self.up[i](cur)
            cur = torch.cat([cur, skips[i]], dim=1)
            cur = self.up_conv[i](cur)
        return cur

    def pattern(self, mag_low: torch.Tensor, wm_map: torch.Tensor) -> torch.Tensor:
        """返回相对扰动图案，取值在 [-1, 1]。

        用 hardtanh 而不是 tanh，是为了让 ±1 可以被精确取到——
        这样"模仿手工嵌入"的预热能真正收敛到目标图案。
        """
        return torch.clamp(self.head(self.features(mag_low, wm_map)), -1.0, 1.0)

    def forward(self, mag_low: torch.Tensor, wm_map: torch.Tensor) -> torch.Tensor:
        p = self.pattern(mag_low, wm_map)
        if self.res_norm:
            rms = p.pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            p = p / rms * self.res_rms
            p = torch.clamp(p, -0.9, 0.9)
        else:
            p = p * self.res_scale
        if self.res_log:
            # 对数域残差：out = (M + floor) * exp(p)
            # 与线性域 out = (M + floor) * (1 + p) 的区别：
            #   · p 的含义变成"相对变化的分贝量"，梯度自动按局部能量缩放；
            #   · 响段和静段获得同等精度的相对控制，不会出现"静段改不动、响段改过头"。
            base = mag_low + (self.res_floor + (self.res_floor_rel * mag_low.mean(dim=2, keepdim=True))
                              + getattr(self, "res_floor_global", 0.0) * mag_low.mean(dim=(2, 3), keepdim=True))
            return torch.exp(torch.log(base.clamp_min(1e-6)) + p)
        # 乘法嵌入在近零频点上写不进任何东西（真实语音的频谱极稀疏），
        # 所以要给一个地板。两种地板可以叠加：
        #   res_floor     绝对地板（全局常数，保证彻底静音处也能写）
        #   res_floor_rel 相对地板（正比于该帧平均能量，安静段自动变小）
        floor = self.res_floor
        if getattr(self, "res_floor_global", 0.0) > 0:
            g = mag_low.mean(dim=(2, 3), keepdim=True)  # (B,C,1,1) 全局平均幅度
            floor = floor + self.res_floor_global * g
        if self.res_floor_rel > 0:
            frame_rms = mag_low.mean(dim=2, keepdim=True)  # (B, C, 1, T)
            floor = floor + self.res_floor_rel * frame_rms
        if getattr(self, "wm_band_hz", 0.0) > 0:
            # 频率掩码：只允许 cutoff 以下的 bin 承载扰动
            bin_hz = 50.0  # 48 kHz / 960 = 50 Hz 每 bin
            k = int(round(self.wm_band_hz / bin_hz))
            mask = torch.zeros_like(mag_low)
            mask[..., : min(k, mag_low.shape[2]), :] = 1.0
        else:
            mask = None
        if self.res_mode == "res":
            # 残差形式：out = M + p·(M + floor)
            # 关键区别：p=0 时输出严格等于 M，地板只调制扰动幅度、不引入直流偏移。
            # 旧的 base*(1+p) 在 p=0 时输出 M+floor，实测地板单独就吃掉 21.5 dB
            # （恒等重建是 136 dB）。只改公式不重训即可从 20.95 → 24.97 dB。
            pert = p * (mag_low + floor)
            if mask is not None:
                pert = pert * mask
            return mag_low + pert
        base = mag_low + floor if (self.res_floor > 0 or self.res_floor_rel > 0) else mag_low
        return base * (1.0 + p)


class DecoderFusion(nn.Module):
    """解码器融合模块：1x1 -> 并联 3/5/7 -> 求和 -> 1x1 -> 4x3 下采样 -> 3x3。"""

    def __init__(self, c: int, mid: int | None = None):
        super().__init__()
        mid = mid or max(8, c // 4)
        self.reduce = nn.Conv2d(c, mid, 1)
        self.branches = nn.ModuleList(
            [nn.Conv2d(mid, mid, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.merge = nn.Conv2d(mid, c, 1)
        self.down = nn.Conv2d(c, c, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.proj = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        x = self.reduce(x)
        y = self.branches[0](x)
        for branch in self.branches[1:]:
            y = y + branch(x)
        y = self.merge(y)
        return self.proj(self.down(y))


class Decoder(nn.Module):
    """共享参数解码器：4 个重复块，末端逐段池化恢复比特。

    pool="max"  论文的 local max pooling，每个比特段只回传一个位置的梯度；
    pool="mean" 段内均值，梯度密集，用于判断"解码器学不动"是不是稀疏梯度导致的。
    """

    def __init__(self, channels=(32, 32, 32, 32), num_bits: int = 100, pool: str = "max",
                 freq_weight: str = "mean"):
        super().__init__()
        blocks = []
        cin = 1
        for c in channels:
            blocks.append(
                nn.ModuleDict({"conv": DoubleConv(cin, c, k=15), "fuse": DecoderFusion(c)})
            )
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(cin, 1, 3, padding=1)
        self.num_bits = num_bits
        self.pool = pool
        # 频率维汇聚方式：
        #   mean   —— 论文口径的等权平均，低能量 bin 与高能量 bin 同权
        #   energy —— 按该 bin 的幅度可靠度加权，低能量 bin（噪声占优）自动降权
        self.freq_weight = freq_weight

    def forward(self, mag_low: torch.Tensor) -> torch.Tensor:
        x = mag_low
        for block in self.blocks:
            x = block["fuse"](block["conv"](x))
        x = self.head(x)  # (B,1,H',T)
        fw = getattr(self, "freq_weight", "mean")
        if fw != "mean":
            # 稀疏谱上大量 bin 的能量低于噪声底，等权平均会让这些 bin 以满权重污染证据。
            # 权重 w = E / (E + median(E))：高于中位数的 bin 接近 1，低于的接近 0。
            # 用输入幅度谱下采样到 H' 后计算，与解码器输出无关（不会自我强化）。
            e = torch.nn.functional.adaptive_avg_pool2d(mag_low, (x.shape[2], 1)).clamp_min(0)
            med = e.median(dim=2, keepdim=True).values.clamp_min(1e-6)
            w = e / (e + med)
            if fw == "energy2":      # 更锐利：只保留明显高于中位数的 bin
                w = w * w
            elif fw == "top50":      # 硬掩码：中位数以下的 bin 直接丢弃
                w = (e >= med).to(e.dtype) + 1e-3
            elif fw == "energy_f":   # 带下限：避免把低能量 bin 彻底压掉（音量攻击会崩）
                w = w.clamp_min(0.3)
            elif fw in ("wiener", "minstat"):
                # 逐频点的时间分位数噪声底（minimum statistics）：
                # 稳态噪声（雨声/AWGN）沿时间取 15% 分位就能估出该频点的噪声底 N；
                # 用 Wiener 增益 w=(1-N/E)+ 或软权重 E/(E+N)，比"帧内中位数"更贴近局部 SNR。
                # 零训练探针：rain 93.5→93.7，微小正收益；是否训进 decoder 另测。
                n0 = torch.quantile(e, 0.15, dim=-1, keepdim=True)
                if fw == "wiener":
                    w = (1.0 - n0 / e.clamp_min(1e-8)).clamp(0.0, 1.0) + 0.05
                else:
                    w = (e / (e + n0)).clamp_min(0.2)
            w = w / w.sum(dim=2, keepdim=True).clamp_min(1e-6)
            x = (x * w).sum(dim=2)
        else:
            x = x.mean(dim=2)  # 频率维汇聚为逐帧证据
        layout = getattr(self, "layout", "block")
        if self.pool == "mean":
            return segment_mean(x, self.num_bits, layout)
        return local_max_pool(x, self.num_bits, layout)


class AudioWatermarkNet(nn.Module):
    def __init__(
        self,
        num_bits: int = 100,
        base: int = 12,
        dec_channels=(32, 32, 32, 32),
        pool: str = "max",
        dual: bool = True,
        use_mass: bool = True,
        freq_weight: str = "mean",
    ):
        super().__init__()
        self.num_bits = num_bits
        self.dual = dual
        self.use_mass = use_mass
        self.encoder = DualEncoderUNet(base=base, dual=dual, use_mass=use_mass)
        self.decoder = Decoder(channels=dec_channels, num_bits=num_bits, pool=pool,
                               freq_weight=freq_weight)

    def embed(self, mag_low: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        b, _, h, t = mag_low.shape
        wm = expand_bits(bits, t, h, getattr(self, "layout", "block"))
        return self.encoder(mag_low, wm)

    def extract(self, mag_low: torch.Tensor) -> torch.Tensor:
        if self.input_norm:
            # 输入能量归一化：把"绝对幅度"从解码器输入里消掉。
            # 音量攻击是纯幅度缩放，归一化后它变成恒等变换；
            # 而水印是乘法嵌入的，相对结构原样保留，所以比特信息不受影响。
            # 这也是让 ReDS（谱形失真）能发挥作用的前提。
            scale = mag_low.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            mag_low = mag_low / scale
        return self.decoder(mag_low)

    def num_parameters(self):
        enc = sum(p.numel() for p in self.encoder.parameters())
        dec = sum(p.numel() for p in self.decoder.parameters())
        return {"encoder": enc, "decoder": dec, "total": enc + dec}
