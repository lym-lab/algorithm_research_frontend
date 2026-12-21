"""ORPHEUS 主优化循环(论文 Algorithm 1)。

δ = ε·tanh(p),Adam(lr=1e-3),T=1000,ε=0.015;
每轮迭代联合三大损失 L = λSEP·L_SEP + λID·L_ID + λPQ·L_PQ。
surrogate / encoders 以可调用对象注入,便于替换 BSRNN 实现。
"""
from dataclasses import dataclass, field

import torch

from .losses.separation import separation_loss
from .losses.identity import identity_loss
from . import dsp


@dataclass
class OrpheusConfig:
    eps: float = 0.015            # 扰动幅度上界
    T: int = 1000                 # 迭代数
    lr: float = 1e-3              # Adam 学习率
    sr: int = 44100
    n_fft: int = 2048
    hop: int = 512
    # 论文正文未给数值的权重,默认 1.0,Phase 2 调参
    lam_sep: float = 1.0          # Eq.(6)  内部 L_CT 权重
    lam_mm: float = 1.0           # Eq.(3)
    lam_ct: float = 1.0           # Eq.(5)
    lam_id: float = 1.0           # Eq.(9)
    lam_pq: float = 1.0           # Eq.(13)
    lam_SEP: float = 1.0          # Eq.(14) 三大项权重
    lam_ID: float = 1.0
    lam_PQ: float = 1.0
    id_on_vocals: bool = False    # 论文 Fig.2:L_ID 作用于分离人声(而非混音)
    eot: bool = False             # R6:变换期望(EOT)——扰动先过随机变换再进代理,强制抗迁移
    lam_VS: float = 0.0           # R7:人声能量抑制项权重(信号级破坏,跨模型可迁移)
    lam_CONT: float = 0.0         # R9:人声←伴奏污染项权重(内容级破坏,瓦解 Whisper 特征)
    lam_SWAP: float = 0.0         # J:干细胞监督跨轨交换权重(需 stems 输入)
    lam_F0: float = 0.0           # A:F0 后验熵最大化权重(需 f0_head 输入,作用于分离人声)
    alt_surrogate: bool = False   # E:隔步交替第二代理(UMX),需 surrogate2 注入
    log_every: int = 100


@dataclass
class LossLogger:
    history: list = field(default_factory=list)

    def append(self, t, l_sep, l_id, l_pq, total):
        self.history.append((t, l_sep, l_id, l_pq, total))


def _eot_augment(x: torch.Tensor) -> torch.Tensor:
    """EOT 随机变换:增益抖动/微噪声/微时移/编码近似(带限+成形噪声)。
    诊断表明扰动被 Demucs 当伴奏滤掉;信道评测进一步显示 Opus/MP3 转码削弱保护,
    故加入 codec 近似变换提升信道鲁棒性(加分项改进)。"""
    c = int(torch.randint(0, 4, (1,)).item())
    if c == 0:
        return x * (0.85 + 0.3 * torch.rand(1, device=x.device))
    if c == 1:
        return x + 0.0012 * torch.randn_like(x)
    if c == 2:
        return torch.roll(x, int(torch.randint(-80, 80, (1,)).item()), dims=-1)
    # c==3:编码近似——随机低通(平滑卷积)+ 轻度成形噪声(模拟有损编解码)
    k = torch.randint(8, 33, (1,)).item() * 2 + 1
    win = torch.hann_window(k, device=x.device)
    win = win / win.sum()
    y = torch.nn.functional.conv1d(
        x.unsqueeze(1), win.view(1, 1, -1), padding=k // 2).squeeze(1)
    return y + 0.0009 * torch.randn_like(y)


def protect(x: torch.Tensor, x_r: torch.Tensor, surrogate, encoders,
            cfg: OrpheusConfig | None = None, logger: LossLogger | None = None,
            stems: tuple | None = None, f0_head=None, surrogate2=None):
    """生成受保护音乐 x_adv。

    参数:
      x        : (B, samples) 原始混音
      x_r      : (B, samples) 远端参考歌手音频(proxy,音色距离最大者)
      surrogate: callable(x) -> (mask, (vocal, acc));需可微、输出带梯度
      encoders : [callable(x) -> embedding];异构说话人编码器集成
      stems    : 可选 (v_true, a_true) 与 x 同长的干细胞;启用 J 跨轨交换损失
    返回:
      x_adv (no grad),以及(若给 logger)逐迭代损失记录
    """
    cfg = cfg or OrpheusConfig()
    device = x.device
    p = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([p], lr=cfg.lr)

    # ---- 缓存常量(算法 1 第 2 行,no grad)----
    with torch.no_grad():
        m_orig, (v_org, a_org) = surrogate(x)
        m_ref, (v_r, _) = surrogate(x_r)
        if surrogate2 is not None and cfg.alt_surrogate:
            # 交替模式:第二代理的缓存(其 mask 为 None,只参与波形级损失)
            m2_orig, (v2_org, a2_org) = surrogate2(x)
            m2_ref, _ = surrogate2(x_r)
        theta_x = dsp.bark_masking_threshold(x, cfg.sr, cfg.n_fft, cfg.hop)
        x_stft = dsp.stft_mag(x, cfg.n_fft, cfg.hop)
        z_x = dsp.tonal_projection(dsp.diff_chroma(x, cfg.sr, cfg.n_fft, cfg.hop))
        if cfg.id_on_vocals:                 # Fig.2:身份编码作用于分离人声
            embs_orig = [e(v_org) for e in encoders]
            embs_ref = [e(v_r) for e in encoders]
        else:                                # Algorithm 1 字面:作用于混音
            embs_orig = [e(x) for e in encoders]
            embs_ref = [e(x_r) for e in encoders]
        a_stft = dsp.stft_mag(a_org)         # R9:伴奏谱(污染目标)

    for t in range(1, cfg.T + 1):
        opt.zero_grad()
        delta = cfg.eps * torch.tanh(p)
        x_adv = x + delta
        x_in = _eot_augment(x_adv) if cfg.eot else x_adv

        # E:隔步交替代理(偶步 BSRNN 带 mask 监督,奇步 UMX 纯波形级)
        use2 = cfg.alt_surrogate and surrogate2 is not None and (t % 2 == 1)
        cur_sur = surrogate2 if use2 else surrogate
        cur_m0, cur_v0, cur_a0 = ((m2_orig, v2_org, a2_org) if use2
                                  else (m_orig, v_org, a_org))

        # 1) 先以纯 FP32 逐编码器链式法则求 d(λ_ID·L_ID)/d(id_src)，避免同时驻留分离器与多编码器计算图
        if cfg.id_on_vocals:
            with torch.no_grad():
                _, (v_tmp, _) = cur_sur(x_in)
            id_in = v_tmp.detach().requires_grad_(True)
        else:
            id_in = x_in.detach().requires_grad_(True)
        l_id_val = 0.0
        for idx, enc in enumerate(encoders):
            emb_i = enc(id_in)
            l_id_i = identity_loss([emb_i], [embs_orig[idx]], [embs_ref[idx]], cfg.lam_id)
            (cfg.lam_ID * l_id_i).backward()
            l_id_val += float(l_id_i.item())
        id_grad = id_in.grad.detach() if id_in.grad is not None else torch.zeros_like(id_in)
        del id_in

        # 2) 分离过程破坏（此时编码器激活图已全部释放，显著降低峰值显存且保持纯 FP32 数学等价梯度）
        m_adv, (v_adv, a_adv) = cur_sur(x_in)
        if m_adv is not None and cur_m0 is not None and m_ref is not None:
            l_sep = separation_loss(m_adv, m_ref, cur_m0, v_adv, a_adv,
                                    cur_v0, cur_a0,
                                    cfg.lam_sep, cfg.lam_mm, cfg.lam_ct)
        else:  # UMX 步:仅跨轨项
            from .losses.separation import cross_track_loss
            l_sep = cfg.lam_sep * cross_track_loss(v_adv, a_adv, cur_v0, cur_a0,
                                                   cfg.lam_ct)
        id_src = v_adv if cfg.id_on_vocals else x_in
        # 3) 感知质量
        z_delta = dsp.tonal_projection(dsp.diff_chroma(delta, cfg.sr, cfg.n_fft, cfg.hop))
        l_har = dsp.harmonic_alignment_loss(z_x, z_delta)
        l_psy = dsp.psychoacoustic_loss(x_stft, x_adv, theta_x, cfg.n_fft, cfg.hop)
        l_pq = l_har + cfg.lam_pq * l_psy

        loss = cfg.lam_SEP * l_sep + cfg.lam_PQ * l_pq + (id_src * id_grad).sum()
        if cfg.lam_VS > 0:  # R7:直接抑制代理分离出的人声能量(信号级)
            loss = loss + cfg.lam_VS * (v_adv ** 2).mean()
        if cfg.lam_CONT > 0:  # R9:分离人声向伴奏谱污染(内容级,瓦解下游内容编码)
            v_stft = dsp.stft_mag(v_adv)
            loss = loss + cfg.lam_CONT * ((v_stft - a_stft).abs().mean()
                                          / a_stft.abs().mean().clamp(min=1e-8))
        if cfg.lam_SWAP > 0 and stems is not None:  # J:干细胞监督跨轨交换
            v_true, a_true = stems                  # 常量,调用方 no_grad 传入
            loss = loss + cfg.lam_SWAP * ((v_adv - a_true).abs().mean()
                                          + (a_adv - v_true).abs().mean())
        if cfg.lam_F0 > 0 and f0_head is not None:  # A:攻击 F0 估计(作用于分离人声)
            loss = loss + cfg.lam_F0 * f0_head(v_adv)
        loss.backward()
        # NaN 守卫:UMX 复数模 sqrt(0) 反向等会产生非有限梯度——跳过该步而非毒化参数
        if not torch.isfinite(p.grad if p.grad is not None else loss).all():
            opt.zero_grad()
            continue
        opt.step()

        if logger is not None and (t % cfg.log_every == 0 or t == 1):
            total_log = float(loss.item() - (id_src * id_grad).sum().item() + cfg.lam_ID * l_id_val)
            logger.append(t, l_sep.item(), l_id_val, l_pq.item(), total_log)

    with torch.no_grad():
        delta = cfg.eps * torch.tanh(p)
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        x_adv = x + delta
    return x_adv.detach()
