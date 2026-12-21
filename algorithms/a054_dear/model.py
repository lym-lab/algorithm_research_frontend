"""DeAR 主体：DWT -> Encoder -> IDWT -> 失真层 -> DWT -> Decoder，含论文损失。

论文 Eq.(1)-(13)：
    A_ac, A_dc = DWT(A)                                    (1)
    A^W_ac = En(A_ac, W) * S + A_ac                        (2)
    L_e = MSE(A_ac, A^W_ac)                                (3)
    L_d = log(1 - D(A^W_ac))                               (4)
    L_w = MSE(W, W')                                       (5)
    A^W = IDWT(A^W_ac, A_dc)                               (6)
    (A^W)_att = D_AR(A^W) = GN(BF(ER(A^W)))                (10)(11)
    W' = De( DWT((A^W)_att).ac )                           (12)
    L = λe·L_e + λd·L_d + λw·L_w      (λe=150, λd=0.01, λw=1)   (13)
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import Decoder, RakeDecoder
from .discriminator import Discriminator
from .distortion import DistortionLayer, IRBank
from .dwt import DWT1d
from .encoder import build_encoder


class DeAR(nn.Module):
    def __init__(self, n_bits: int = 100, sr: int = 44100, seg_len: int = 100000,
                 channels: int = 32, n_blocks: int = 5, n_down: int = 4,
                 wavelet: str = "haar", wm_mode: str = "full",
                 ir_bank: Optional[IRBank] = None, hp: float = 1000.0, lp: float = 4000.0,
                 snr_range: tuple = (20.0, 25.0), bp_mode: str = "freq",
                 enhanced: bool = False, enhanced_ops: tuple = (), enhanced_p: float = 0.5,
                 dec_pool: str = "global",
                 max_res: float = 0.3,
                 enc_norm: str = "free", target_rms: float = 0.006,
                 enc_arch: str = "codebook", gain_init: float = 0.04,
                 chip: int = 8, n_taps: int = 16, tap_step: int = 1,
                 p_reverb: float = 1.0, p_bandpass: float = 1.0, p_noise: float = 1.0,
                 lam_e: float = 150.0, lam_d: float = 0.01, lam_w: float = 1.0):
        super().__init__()
        self.n_bits = n_bits
        self.sr = sr
        self.seg_len = seg_len
        self.wavelet = wavelet
        self.lam_e, self.lam_d, self.lam_w = lam_e, lam_d, lam_w

        self.dwt = DWT1d(wavelet)
        self.encoder = build_encoder(
            arch=enc_arch, n_bits=n_bits, channels=channels, n_blocks=n_blocks,
            wm_mode=wm_mode, max_res=max_res, norm_mode=enc_norm, target_rms=target_rms,
            gain_init=gain_init, chip=chip)
        if dec_pool == "rake":
            self.decoder = RakeDecoder(n_bits=n_bits, channels=channels,
                                       n_blocks=max(2, n_blocks // 2), chip=chip,
                                       n_taps=n_taps, tap_step=tap_step)
        else:
            self.decoder = Decoder(n_bits=n_bits, channels=channels, n_down=n_down,
                                   pool=dec_pool, chip=chip)
        self.discriminator = Discriminator(channels=channels)
        # 失真层无需梯度参数（IR/滤波器为固定 buffer）
        self.dist_device = None       # None = 与前向同设备；CPU = 失真层单独在 CPU 跑（FFT 不可用时）
        self.distortion = DistortionLayer(
            sr=sr, ir_bank=ir_bank, hp=hp, lp=lp, snr_range=snr_range, bp_mode=bp_mode,
            enhanced=enhanced, enhanced_ops=enhanced_ops, enhanced_p=enhanced_p,
            p_reverb=p_reverb, p_bandpass=p_bandpass, p_noise=p_noise)

    # ------------------------------------------------------------------ #
    def set_distortion_device(self, dev) -> None:
        """把失真层（无学习参数）单独放到某个设备上。

        昇腾上若 torch.fft 不可用，可让混响/带通在 CPU 上算（每步只是几百 KB 的拷贝），
        梯度依然能回传到 NPU 上的编码器。
        """
        import torch as _t
        if dev is None:
            self.dist_device = None
            return
        d = _t.device(dev)
        self.distortion.to(d)
        self.dist_device = d

    def distort(self, aw: torch.Tensor, enhanced=None) -> torch.Tensor:
        d = self.dist_device
        if d is not None and aw.device != d:
            buf = next(self.distortion.buffers(), None)
            if buf is None or buf.device != d:
                self.distortion.to(d)          # 只在设备确实不一致时搬一次，避免每步都调用 .to()
            return self.distortion(aw.to(d), enhanced=enhanced).to(aw.device)
        return self.distortion(aw, enhanced=enhanced)

    # ------------------------------------------------------------------ #
    def embed_coef(self, ac: torch.Tensor, w: torch.Tensor, strength: float = 1.0):
        r = self.encoder(ac, w)
        return r * strength + ac

    def forward(self, audio: torch.Tensor, w: torch.Tensor, strength: float = 1.0,
                use_enhanced: Optional[bool] = None, return_audio: bool = False,
                lam_e: Optional[float] = None) -> Dict:
        """audio: (B,1,N) 时域;  w: (B,K) ∈ {-1,+1}

        lam_e 可外部传入（训练时用 curriculum 从 lam_e_start 线性升到论文的 150，
        否则保真项在初期梯度上完全压制水印项，编码器会坍缩到"不嵌入"，
        见 docs/00_开工前评估报告.md 的说明）。
        """
        ac, dc = self.dwt(audio)
        aw_ac = self.embed_coef(ac, w, strength)
        aw = self.dwt.inverse(aw_ac, dc)

        att = self.distort(aw, enhanced=use_enhanced)
        att_ac, _ = self.dwt(att)
        w_hat = self.decoder(att_ac)

        # ---- 损失 ----
        l_e = F.mse_loss(aw_ac, ac)                       # Eq.(3)
        l_w = F.mse_loss(w_hat, w)                        # Eq.(5)
        z_fake = self.discriminator(aw_ac)
        with torch.no_grad():
            z_real = self.discriminator(ac)
        # L_d = log(1 - D(fake)) = -softplus(z_fake)  (见 src/model.py 说明)
        l_d_gen = F.softplus(z_fake).mean()
        l_d_disc = F.softplus(-z_real).mean() + F.softplus(z_fake.detach()).mean()
        lam_e_eff = self.lam_e if lam_e is None else lam_e
        total = lam_e_eff * l_e + self.lam_d * l_d_gen + self.lam_w * l_w

        with torch.no_grad():
            bits = (w_hat > 0).float() * 2 - 1
            acc = (bits == w).float().mean()
            snr = _snr(audio, aw)
        out = {
            "loss": total, "l_e": l_e.detach(), "l_w": l_w.detach(),
            "l_d_gen": l_d_gen.detach(), "l_d_disc": l_d_disc.detach(),
            "acc": acc, "snr": snr,
            "aw_ac": aw_ac, "ac": ac, "w_hat": w_hat,
        }
        if return_audio:
            out["aw"] = aw
            out["att"] = att
        return out

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def embed_waveform(self, audio: torch.Tensor, w: torch.Tensor,
                       strength: float = 1.0) -> torch.Tensor:
        """(B,1,N) -> (B,1,N) 含水印音频（不含失真层）。"""
        ac, dc = self.dwt(audio)
        aw_ac = self.embed_coef(ac, w, strength)
        return self.dwt.inverse(aw_ac, dc)

    @torch.no_grad()
    def extract_bits(self, audio: torch.Tensor) -> torch.Tensor:
        """(B,1,N) -> (B,K) in {-1,+1}"""
        ac, _ = self.dwt(audio)
        return (self.decoder(ac) > 0).float() * 2 - 1


def _snr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    num = (ref ** 2).sum(dim=-1)
    den = ((est - ref) ** 2).sum(dim=-1) + eps
    return 10 * torch.log10(num / den)


def build_model(cfg: dict, ir_bank: Optional[IRBank] = None) -> DeAR:
    """按配置字典构建模型（deploy 端只需 encoder+decoder+dwt）。"""
    return DeAR(
        n_bits=cfg.get("n_bits", 100),
        sr=cfg.get("sr", 44100),
        seg_len=cfg.get("seg_len", 100000),
        channels=cfg.get("channels", 32),
        n_blocks=cfg.get("n_blocks", 5),
        n_down=cfg.get("n_down", 4),
        wavelet=cfg.get("wavelet", "haar"),
        wm_mode=cfg.get("wm_mode", "full"),
        ir_bank=ir_bank,
        hp=cfg.get("hp", 1000.0),
        lp=cfg.get("lp", 4000.0),
        snr_range=tuple(cfg.get("snr_range", (20.0, 25.0))),
        bp_mode=cfg.get("bp_mode", "freq"),
        enhanced=cfg.get("enhanced", False),
        enhanced_ops=tuple(cfg.get("enhanced_ops", ())),
        enhanced_p=cfg.get("enhanced_p", 0.5),
        lam_e=cfg.get("lam_e", 150.0),
        lam_d=cfg.get("lam_d", 0.01),
        lam_w=cfg.get("lam_w", 1.0),
        dec_pool=cfg.get("dec_pool", "global"),
        max_res=cfg.get("max_res", 0.3),
        enc_norm=cfg.get("enc_norm", "free"),
        enc_arch=cfg.get("enc_arch", "codebook"),
        gain_init=cfg.get("gain_init", 0.04),
        chip=cfg.get("chip", 8),
        n_taps=cfg.get("n_taps", 16),
        tap_step=cfg.get("tap_step", 1),
        target_rms=cfg.get("target_rms", 0.006),
        p_reverb=cfg.get("p_reverb", 1.0),
        p_bandpass=cfg.get("p_bandpass", 1.0),
        p_noise=cfg.get("p_noise", 1.0),
    )
