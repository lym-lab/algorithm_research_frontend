"""a009（Enkidu）适配器：通用频域扰动（UFP）的"一次性训练 + 实时叠加"。

与 a001 的本质区别：
- a001 是**逐条**优化 500 步（一条音频一次优化，RTF>1，不能实时）；
- a009 是**一次性**优化一个可复用的频域扰动 δ（对所有人都能用），之后每条音频只是
  STFT → 平铺相加 → 加 Wiener 平滑 → iSTFT，所以能做到"实时"（RTC<0.001）。

因此本适配器的 `protect()` 分两段：`fit()`（慢，一次）与 `apply()`（快，每条）。
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np

from src.core.config import CONFIG, Config
from src.core.io import Audio
from src.core.seeds import seed_everything

ENKIDU_DIR = os.path.join(os.path.dirname(CONFIG.upstream), "Enkidu")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class A009Adapter:
    slug = "a009"
    title = "Enkidu（通用频域扰动 UFP，可实时）"
    supports = {"protect", "transcribe"}
    sample_rate = 16000

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or CONFIG
        self.device = None
        self.model = None
        self.enkidu = None
        self.noise = None  # (real, imag)
        self.fit_meta: dict = {}

    # ------------------------------------------------------------ 生命周期
    def load(self, device: str | None = None) -> None:
        if self.enkidu is not None and device in (None, self.device):
            return
        self.device = device or self.cfg.resolve_device()
        if ENKIDU_DIR not in sys.path:
            sys.path.insert(0, ENKIDU_DIR)
        from core import Enkidu  # noqa: PLC0415

        from src.core.metrics import SpeakerEmbedder  # noqa: PLC0415

        # 复用 a001 也用的 ECAPA 单例（speechbrain 的 symlink 问题已在 metrics 里处理）
        self.embedder = SpeakerEmbedder.get(device=self.device, savedir=os.path.join(self.cfg.root, "checkpoints", "ecapa"))
        self.model = self.embedder.model
        self.enkidu = Enkidu(
            model=self.model,
            steps=self.cfg.enkidu_steps,
            alpha=self.cfg.enkidu_alpha,
            mask_ratio=self.cfg.enkidu_mask_ratio,
            frame_length=self.cfg.enkidu_frame_length,
            noise_level=self.cfg.enkidu_noise_level,
            noise_smooth=self.cfg.enkidu_noise_smooth,
            sample_rate=self.sample_rate,
            device=self.device,
        )

    def fingerprint(self) -> str:
        parts = [
            self.slug,
            str(self.cfg.enkidu_steps),
            f"{self.cfg.enkidu_alpha}",
            f"{self.cfg.enkidu_mask_ratio}",
            str(self.cfg.enkidu_frame_length),
            f"{self.cfg.enkidu_noise_level}",
            str(self.cfg.enkidu_noise_smooth),
            str(self.cfg.device),
        ]
        ecapa = os.path.join(self.cfg.checkpoints, "ecapa", "embedding_model.ckpt")
        parts.append(_sha256(ecapa)[:12] if os.path.exists(ecapa) else "ecapa:missing")
        parts.append(_sha256(os.path.join(ENKIDU_DIR, "core", "enkidu.py"))[:12])
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def set_device(self, device: str) -> None:
        """把模型 / 窗函数 / 已学好的 UFP 一起搬设备（CPU 实时性对比要用）。"""
        if self.enkidu is None:
            self.device = device
            return
        self.enkidu.device = device
        self.enkidu.window = self.enkidu.window.to(device)
        self.enkidu.model.to(device)
        if getattr(self, "embedder", None) is not None:
            self.embedder.device = device  # 单例，必须同步，否则 CPU/GPU 混用
        if self.noise is not None:
            self.noise = (self.noise[0].to(device), self.noise[1].to(device))
        self.device = device

    # ------------------------------------------------------------ 一次性训练
    def fit(self, audios: list[Audio], tag: str = "ufp", quiet: bool = True) -> dict:
        """用一批音频优化通用频域扰动。audios 会统一到 16 kHz 单声道。"""
        self.load()
        import io
        import contextlib

        import torch
        from src.core.io import resample

        seed_everything(self.cfg.seed, "enkidu", tag)
        tensors = []
        for a in audios:
            a16 = resample(a, self.sample_rate)
            tensors.append(torch.from_numpy(a16.wav).float().reshape(1, -1))

        t0 = time.time()
        buf = io.StringIO()
        align = getattr(self.cfg, "enkidu_align", "upstream")
        paper_meta: dict = {}
        if align == "paper":
            # 论文 Alg.1：N(0,1) 初始化、时序增广、L=Lfea+λLper、‖δ‖∞≤ε、FreqSmoother
            from src.plugins.a009.paper_align import train_paper

            real, imag, paper_meta = train_paper(
                self.enkidu, tensors, eps=getattr(self.cfg, "enkidu_eps", None), quiet=False)
        elif align in ("paper_band", "paper_band_gate", "paper_plus"):
            # L4 Enkidu-Plus：共振峰频带重分配 + 语音能量包络门控 + 可微信道 EoT
            from src.plugins.a009.paper_align import train_paper_plus

            real, imag, paper_meta = train_paper_plus(
                self.enkidu, tensors, align=align,
                eps=getattr(self.cfg, "enkidu_eps", None), quiet=False)
        else:
            with contextlib.redirect_stdout(buf):
                real, imag = self.enkidu(tensors)
        elapsed = time.time() - t0
        self.noise = (real.to(self.device), imag.to(self.device))
        self.fit_meta = {
            "n_train": len(tensors),
            "train_seconds": round(elapsed, 2),
            "steps": self.cfg.enkidu_steps,
            "frame_length": self.cfg.enkidu_frame_length,
            "noise_level": self.cfg.enkidu_noise_level,
            "align": align,
            "float_range": round(float(real.abs().max()), 4),
            "log_tail": buf.getvalue().strip().splitlines()[-3:],
            **paper_meta,
        }
        self.save_ufp()
        return self.fit_meta

    # ------------------------------------------------------------ UFP 缓存
    def _ufp_name(self) -> str:
        # 缓存键必须包含数据来源：以前只有 steps/L/n，换了 manifest/说话人仍会命中旧缓存
        # （2026-12-11 实际踩到：spk4014 的实验复用了 spk4446 训出的 UFP）。
        tag = getattr(self.cfg, "enkidu_ufp_tag", "") or ""
        suffix = f"_{tag}" if tag else ""
        align = getattr(self.cfg, "enkidu_align", "upstream")
        asfx = f"_{align}" if align and align != "upstream" else ""
        return (f"ufp_s{self.cfg.enkidu_steps}_L{self.cfg.enkidu_frame_length}"
                f"_n{self.cfg.enkidu_train_samples}{suffix}{asfx}.npz")

    def ufp_path(self) -> str:
        """写入位置（.cache 是可写卷；checkpoints 随权重交付、只读）。"""
        return os.path.join(self.cfg.cache, "a009", self._ufp_name())

    def ufp_shipped_path(self) -> str:
        """随权重一起交付的位置（文档/部署脚本都写的是 checkpoints/a009）。"""
        return os.path.join(self.cfg.checkpoints, "a009", self._ufp_name())

    def save_ufp(self) -> str | None:
        if self.noise is None:
            return None
        p = self.ufp_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, real=self.noise[0].cpu().numpy(), imag=self.noise[1].cpu().numpy())
        return p

    def load_ufp(self, path: str | None = None) -> bool:
        """有缓存就直接用（部署时不必每次重训）。支持显式 path（BX-3A 跨说话人冷启动）。"""
        if path is not None:
            p = path if os.path.exists(path) else None
        else:
            p = next((q for q in (self.ufp_shipped_path(), self.ufp_path()) if os.path.exists(q)), None)
        if p is None:
            return False
        import torch

        d = np.load(p)
        self.noise = (torch.from_numpy(d["real"]).float(), torch.from_numpy(d["imag"]).float())
        if self.device:
            self.noise = (self.noise[0].to(self.device), self.noise[1].to(self.device))
        self.fit_meta = {"loaded_from": p}
        return True

    def warmup(self) -> None:
        """跑一次空音频把 cuFFT/cuDNN 的首次开销排除在 RTC 统计之外。

        实测 5.6 s 音频首次 apply 是 143 ms，第 2 次起 0.4 ms——首次是 CUDA 上下文/plan
        初始化，不预热会把 RTC 高估 300 倍。
        """
        import numpy as np

        if self.noise is None:
            return
        self.apply(Audio(wav=np.zeros(16000, dtype=np.float32), sr=self.sample_rate))

    # ------------------------------------------------------------ 逐条叠加
    def _add_noise_full(self, wave, real, imag, level: float, smooth: bool):
        """与上游 add_noise 同式，但把尾部余数帧也覆盖（论文 Eq.10 的 mod 平铺）。

        上游 `patch_num = frames // 120` 会漏掉 (frames mod 120) 帧；一段 5.6 s 音频
        就有 1.8 s 与原始逐比特相同，等于那段完全没被保护。
        """
        import torch

        e = self.enkidu
        dev = self.device
        stft = torch.stft(
            input=wave.reshape(-1),
            n_fft=e.n_fft,
            hop_length=e.hop_length,
            win_length=e.win_length,
            return_complex=True,
            window=e.window.to(dev),
        ).unsqueeze(0)
        r, i = stft.real.clone(), stft.imag.clone()
        frames = stft.shape[-1]
        length = e.frame_length
        full, rem = divmod(frames, length)
        for idx in range(full):
            r[:, :, idx * length:(idx + 1) * length] += real * level
            i[:, :, idx * length:(idx + 1) * length] += imag * level
        if rem:
            r[:, :, full * length:] += real[:, :, :rem] * level
            i[:, :, full * length:] += imag[:, :, :rem] * level
        spec = torch.complex(r, i)
        if smooth:
            from core.enkidu import WienerFilter

            spec = WienerFilter()(spec)
        out = torch.istft(
            spec,
            n_fft=e.n_fft,
            hop_length=e.hop_length,
            win_length=e.win_length,
            window=e.window.to(dev),
            length=wave.numel(),
        )
        return out.reshape(1, -1).clamp(-1.0, 1.0)

    def apply(self, audio: Audio, noise_level: float | None = None,
              noise_smooth: bool | None = None) -> tuple[Audio, dict]:
        """把已训练好的 UFP 叠加到任意长度音频上（实时路径）。"""
        if self.noise is None:
            raise RuntimeError("请先 fit() 得到 UFP，或加载已缓存的 UFP")
        import torch
        from src.core.io import resample

        a16 = resample(audio, self.sample_rate)
        wave = torch.from_numpy(a16.wav).float().reshape(1, -1)
        lvl = self.cfg.enkidu_noise_level if noise_level is None else noise_level
        smooth = self.cfg.enkidu_noise_smooth if noise_smooth is None else noise_smooth
        use_cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()

        def _sync() -> None:
            if use_cuda:
                torch.cuda.synchronize()

        # 刚 fit 出来的 UFP 可能还在 CPU（enkidu 返回的张量不一定跟模型同设备），
        # 这里统一搬一次，否则 _add_noise_full 里 cuda + cpu 会炸。
        real = self.noise[0].to(self.device)
        imag = self.noise[1].to(self.device)
        # GPU 上是异步 kernel：不同步的话计时只量到"发射"，不是墙钟
        _sync()
        t0 = time.perf_counter()
        align = getattr(self.cfg, "enkidu_align", "upstream")
        if align == "paper":
            from src.plugins.a009.paper_align import add_noise_paper

            out = add_noise_paper(self.enkidu, wave.to(self.device), real, imag, lvl,
                                  random_offset=False)
        elif align in ("paper_band", "paper_band_gate", "paper_plus"):
            from src.plugins.a009.paper_align import PLUS_MODES, add_noise_paper_plus

            use_band, use_gate, _use_eot = PLUS_MODES[align]
            out = add_noise_paper_plus(
                self.enkidu, wave.to(self.device), real, imag, lvl,
                random_offset=False, mask_ratio=0.0,
                use_band_mask=use_band, use_energy_gate=use_gate,
            )
        elif self.cfg.enkidu_full_coverage:
            out = self._add_noise_full(wave.to(self.device), real, imag, lvl, smooth)
        else:
            out = self.enkidu.add_noise(wave.to(self.device), real, imag,
                                        mask_ratio=0.0, random_offset=False, noise_smooth=smooth)
        _sync()
        elapsed = time.perf_counter() - t0
        wav = out.detach().cpu().numpy().reshape(-1)
        n = min(len(wav), len(a16.wav))
        from src.core.metrics import snr_db

        meta = {
            "slug": self.slug,
            "align": align,
            "rtc": elapsed / max(a16.duration, 1e-9),
            "elapsed_s": elapsed,
            "duration_s": a16.duration,
            "snr_db": snr_db(a16.wav[:n], wav[:n]),
            "noise_level": lvl,
            "noise_smooth": smooth,
            "full_coverage": bool(self.cfg.enkidu_full_coverage),
        }
        return Audio(wav=wav.astype(np.float32), sr=self.sample_rate), meta

    # 与 a001 同名的统一接口
    def protect(self, audio: Audio, tag: str = "", **kw) -> tuple[Audio, dict]:
        if self.noise is None:
            raise RuntimeError("a009 需要先 fit()（训练通用扰动），再 protect()")
        return self.apply(audio, **kw)

    def transcribe(self, audio: Audio, engine: str = "whisper", language: str = "en") -> str:
        """Enkidu 的保护目标是"克隆不出本人"，不改语义，所以转写用于验证可懂度。"""
        import torch  # noqa: F401
        import tempfile

        import whisper
        from src.core.io import save_audio

        if not hasattr(self, "_whisper") or self._whisper is None:
            from src.plugins.a001.adapter import _ensure_whisper_weights

            name = self.cfg.enkidu_whisper or self.cfg.whisper_model
            # checkpoints/whisper 是"随权重交付"的位置（large-v3 2.9 GB 已在那里）；
            # 只有缺文件时才走 .cache 的自下载（会校验 sha256）
            shipped = os.path.join(self.cfg.checkpoints, "whisper")
            if os.path.exists(os.path.join(shipped, f"{name}.pt")):
                root = shipped
            else:
                root = os.path.join(self.cfg.cache, "whisper")
                _ensure_whisper_weights(name, root)
            self._whisper = whisper.load_model(name, device=self.device, download_root=root)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.wav")
            save_audio(p, audio)
            return self._whisper.transcribe(p, language=language)["text"]

    def describe(self) -> dict:
        return {
            "slug": self.slug,
            "title": self.title,
            "supports": sorted(self.supports),
            "sample_rate": self.sample_rate,
            "fingerprint": self.fingerprint(),
        }
