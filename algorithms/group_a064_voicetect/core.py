"""VoiceTect 算法核心（服务化封装）。

论文：Prosody Disruptor for Voice Protection Against Unauthorized Speech Synthesis

与 VoiceTect.ipynb 的算法部分逐行对应，去掉数据集划分、绘图与批量脚本，
只保留「一段音频进 -> 保护音频 + 客观指标出」这条稳定路径，
供 FastAPI 服务（main.py）调用。

依赖：torch / torchaudio / torchcrepe / soundfile / numpy
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchcrepe
from torchaudio.transforms import Resample

# 论文默认扰动预算：音频取值域 [0,1] 上的 L∞ 上限 8/255（满量程 3.1%）
EPSILON_PAPER = 8 / 255

SUPPORTED_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


@dataclass
class VoiceTectConfig:
    # ---- 论文超参数 ----
    sample_rate: int = 16000          # CREPE 固定 16 kHz
    epsilon: float = EPSILON_PAPER    # L∞ 扰动预算
    num_iter: int = 100               # PGD 迭代次数
    lr: float = 5e-4                  # Adam 学习率
    tau: float = 0.3                  # 音高置信度阈值（只优化高置信帧）
    alpha: float = 1.0                # softplus 温度系数
    lambda_energy: float = 0.2        # 能量损失权重
    lambda_stft: float = 0.2          # 感知正则权重
    # ---- CREPE 分帧参数 ----
    crepe_capacity: str = "full"      # "full"（论文）或 "tiny"（省显存）
    window_size: int = 1024           # 64 ms @16 kHz
    hop_size: int = 160               # 10 ms @16 kHz
    # ---- 工程实现 ----
    chunk_frames: int = 400           # 每块前向的帧数（400 帧 ≈ 4 s）
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- 音频 IO

def load_audio(path, sample_rate: int = 16000):
    """读音频 -> (wav01 [1,N] in [0,1], peak, 原采样率)。

    统一到 16 kHz / 单声道 / [0,1]：epsilon=8/255 的取值基准就是 [0,1]，
    且 CREPE 只接受 16 kHz。
    """
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)      # [N, ch]
    if x.shape[0] == 0:
        raise ValueError("音频为空")
    x = torch.from_numpy(np.ascontiguousarray(x)).mean(dim=1, keepdim=True).T.contiguous()
    if sr != sample_rate:
        x = Resample(sr, sample_rate)(x)
    peak = float(x.abs().max())
    if peak < 1e-6:
        raise ValueError("音频接近全零，无法处理")
    return (x / peak + 1.0) / 2.0, peak, sr


def save_audio(path, wav01, peak: float = 1.0, sample_rate: int = 16000):
    """[0,1] 保护音频 -> 写盘（PCM_16），并还原到原始电平。"""
    y = (wav01.detach().to(torch.float32) * 2.0 - 1.0) * peak
    sf.write(str(path), y.squeeze(0).cpu().numpy(), sample_rate, subtype="PCM_16")


# ------------------------------------------------- CREPE 音高置信度提取器

class CrepePitchConfidence:
    """固定权重的 CREPE 前向封装：输出帧级音高置信度与帧级能量片段。

    实现要点（与论文一致）：
      * 分帧与 torchcrepe.preprocess 对齐：两端各补 512 点 -> unfold(1024, 160) -> 逐帧去均值、按帧标准差归一化；
      * 模型末尾是 sigmoid，输出 (0,1) 的 360 维音高激活，每帧最大值即置信度；
      * 权重全程冻结，只有输入波形参与优化。
    """

    def __init__(self, capacity: str = "full", device=None):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        torchcrepe.load.model(str(self.device), capacity)   # 绑定 torchcrepe.infer.model
        self.model = torchcrepe.infer.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.window_size = 1024
        self.hop_size = 160
        self.pitch_bins = 360

    def _frames(self, wav):
        """与 torchcrepe.preprocess 对齐的分帧：返回 (去直流帧, 归一化帧)。"""
        padded = F.pad(wav, (self.window_size // 2, self.window_size // 2))
        raw = padded.unfold(-1, self.window_size, self.hop_size)          # [B,T,1024]
        centered = raw - raw.mean(dim=-1, keepdim=True)                   # 去直流，供能量计算
        scaled = centered / centered.std(dim=-1, keepdim=True).clamp_min(1e-10)
        return centered, scaled

    def __call__(self, wav, chunk: int | None = None):
        """返回 (confidence [B,T] in (0,1), centered_frames [B,T,1024])。"""
        centered, scaled = self._frames(wav)
        b, t, _ = scaled.shape
        if t == 0:
            return wav.new_zeros((wav.shape[0], 0)), centered
        chunk = t if chunk is None else chunk
        acts = []
        for i in range(0, t, chunk):
            seg = scaled[:, i:i + chunk].reshape(-1, self.window_size).contiguous()
            acts.append(self.model(seg))
        acts = torch.cat(acts, 0).reshape(b, t, self.pitch_bins)
        return acts.amax(dim=-1), centered

    def warmup(self, chunk_samples: int = 64000) -> float:
        """固定形状预热：让 cuDNN 为该形状的 fwd+bwd 选好算法（只付一次）。

        因为主循环把音频补齐到整数块，每个分块的张量形状恒为
        [chunk_frames, 1024]，所以这里预热一次即可覆盖后续所有请求。
        """
        frames = chunk_samples // self.hop_size + 1
        x = torch.zeros(frames, self.window_size, device=self.device, requires_grad=True)
        t0 = time.perf_counter()
        self.model(x).mean().backward()
        x.grad = None
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0


# ---------------------------------------------------------------- 三项损失

STFT_CONFIGS = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]


def frame_rms(centered_frames):
    """帧级 RMS 能量（已去直流）[B,T]"""
    return torch.sqrt(centered_frames.pow(2).mean(dim=-1) + 1e-10)


def voiced_mask(confidence, tau: float):
    """高置信（有话）帧掩码"""
    return (confidence >= tau).to(confidence.dtype)


def pitch_disruption_loss(confidence, mask, tau: float, alpha: float):
    """音高置信度破坏：softplus((c - tau)/alpha)，仅统计有话帧"""
    penalty = F.softplus((confidence - tau) / alpha) * mask
    denom = mask.sum(dim=-1).clamp_min(1.0)
    return (penalty.sum(dim=-1) / denom).mean()


def energy_variance_loss(rms, mask):
    """能量方差破坏：有话帧 RMS 的相对方差（越小能量越平坦）"""
    denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (rms * mask).sum(dim=-1, keepdim=True) / denom
    var = ((rms - mean).pow(2) * mask).sum(dim=-1) / denom.squeeze(-1)
    return (var / (mean.squeeze(-1).pow(2) + 1e-8)).mean()


def multiscale_stft_loss(clean, adv, configs=STFT_CONFIGS):
    """多尺度 STFT 幅度谱相对偏差（尺度归一，λ 才能跨样本通用）"""
    total, used = None, 0
    for n_fft, hop, win in configs:
        if clean.shape[-1] < n_fft:
            continue
        w = torch.hann_window(win, device=clean.device, dtype=clean.dtype)
        c = torch.stft(clean, n_fft=n_fft, hop_length=hop, win_length=win,
                       window=w, center=False, return_complex=True).abs()
        a = torch.stft(adv, n_fft=n_fft, hop_length=hop, win_length=win,
                       window=w, center=False, return_complex=True).abs()
        rel = (a - c).flatten(1).norm(dim=1) / (c.flatten(1).norm(dim=1) + 1e-8)
        term = rel.mean()
        total = term if total is None else total + term
        used += 1
    if used == 0:
        return clean.new_zeros(())
    return total / used


# ------------------------------------------------------ Algorithm 1 主循环

class VoiceTect:
    """论文 Algorithm 1：固定 CREPE + 韵律损失 + Adam + L∞ 投影。"""

    def __init__(self, cfg: VoiceTectConfig, extractor: CrepePitchConfidence, device):
        self.cfg = cfg
        self.ext = extractor
        self.device = torch.device(device)

    def _losses(self, clean_seg, adv_seg, valid_len=None, valid_frames=None):
        conf, centered = self.ext(adv_seg)
        if valid_frames is not None:                 # 丢弃尾部补齐的无效帧
            conf = conf[:, :valid_frames]
            centered = centered[:, :valid_frames]
        rms = frame_rms(centered)
        mask = voiced_mask(conf, self.cfg.tau)
        l_pitch = pitch_disruption_loss(conf, mask, self.cfg.tau, self.cfg.alpha)
        l_energy = energy_variance_loss(rms, mask)
        if valid_len is not None:                    # 丢弃尾部补齐的无效样本
            clean_seg, adv_seg = clean_seg[:, :valid_len], adv_seg[:, :valid_len]
        l_stft = multiscale_stft_loss(clean_seg, adv_seg)
        total = l_pitch + self.cfg.lambda_energy * l_energy + self.cfg.lambda_stft * l_stft
        return total, (float(l_pitch), float(l_energy), float(l_stft))

    def protect(self, wav01, verbose: bool = False):
        """wav01: [1,N] in [0,1] -> (protected [1,N] in [0,1], info dict)"""
        cfg, dev = self.cfg, self.device
        wav = wav01.to(dev)
        n = wav.shape[-1]
        if n < cfg.window_size:
            raise ValueError("音频太短（< 64 ms），请提供更长片段")

        step = cfg.chunk_frames * cfg.hop_size        # 每块的样本数
        pad = (-n) % step                             # 补齐到整数块：分块形状固定，
        padded = F.pad(wav, (0, pad)) if pad else wav  # cuDNN 只需调优一次

        delta = torch.zeros_like(padded, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=cfg.lr)
        t0 = time.perf_counter()

        for it in range(cfg.num_iter):
            opt.zero_grad(set_to_none=True)
            rows = []
            for s in range(0, padded.shape[-1], step):
                valid_len = min(n, s + step) - s                # 该块内真实音频长度
                valid_frames = (valid_len - cfg.window_size) // cfg.hop_size + 1
                if valid_frames < 1:
                    continue
                clean_seg = padded[:, s:s + step]
                loss, terms = self._losses(clean_seg, clean_seg + delta[:, s:s + step],
                                           valid_len, valid_frames)
                loss.backward()                                 # 分块累积梯度，每轮只更新一次
                rows.append(terms)
            if not rows:
                break
            opt.step()
            with torch.no_grad():                               # L∞ 投影 + 波形合法域约束
                delta.data.clamp_(-cfg.epsilon, cfg.epsilon)
                delta.data.copy_((padded + delta.data).clamp_(0.0, 1.0) - padded)
            if verbose and (it % 10 == 0 or it == cfg.num_iter - 1):
                m = np.mean(rows, axis=0)
                print(f"iter {it:3d}/{cfg.num_iter}  pitch={m[0]:.4f}  energy={m[1]:.4f}  "
                      f"stft={m[2]:.4f}  max|delta|={float(delta.abs().max()):.4f}")

        adv = torch.clamp(padded + delta.data, 0.0, 1.0)[..., :n].detach()
        info = {"sec": time.perf_counter() - t0,
                "max_delta": float((adv - wav).abs().max()),
                "iters": cfg.num_iter}
        return adv, info

    @torch.no_grad()
    def confidence(self, wav01):
        """整段音频的帧级音高置信度（与 protect 相同的固定形状分块）。"""
        wav = wav01.to(self.device)
        n = wav.shape[-1]
        step = self.cfg.chunk_frames * self.cfg.hop_size
        pad = (-n) % step
        padded = F.pad(wav, (0, pad)) if pad else wav
        confs = []
        for s in range(0, padded.shape[-1], step):
            valid_len = min(n, s + step) - s
            valid_frames = (valid_len - self.cfg.window_size) // self.cfg.hop_size + 1
            if valid_frames < 1:
                continue
            c, _ = self.ext(padded[:, s:s + step])
            confs.append(c[:, :valid_frames])
        return torch.cat(confs, dim=-1)


# ---------------------------------------------------------------- 客观指标

@torch.no_grad()
def protection_report(clean, adv, vt: VoiceTect, device=None) -> dict:
    """扰动强度 + 音高置信度变化 + 谱距离（不依赖下游 TTS 即可自证效果）"""
    cfg = vt.cfg
    device = device or vt.device
    clean, adv = clean.to(device), adv.to(device)
    delta = adv - clean
    snr = 10 * math.log10((float(clean.pow(2).sum()) + 1e-12) / (float(delta.pow(2).sum()) + 1e-12))

    conf_c = vt.confidence(clean)
    conf_a = vt.confidence(adv)
    m_c = conf_c >= cfg.tau
    m_a = conf_a >= cfg.tau
    conf_before = float(conf_c[m_c].mean()) if m_c.any() else float(conf_c.mean())
    conf_after = float(conf_a[m_a].mean()) if m_a.any() else float(conf_a.mean())

    n_fft, hop = 1024, 256
    w = torch.hann_window(n_fft, device=clean.device, dtype=clean.dtype)
    c = torch.stft(clean, n_fft, hop, n_fft, w, return_complex=True).abs().squeeze(0)
    a = torch.stft(adv, n_fft, hop, n_fft, w, return_complex=True).abs().squeeze(0)
    floor = c.max() * 1e-3
    mask = c > floor
    lsd = float((20 * torch.log10(a.clamp_min(1e-7)) - 20 * torch.log10(c.clamp_min(1e-7))).abs()[mask].mean())

    return {
        "snr_db": round(snr, 2),
        "lsd_db": round(lsd, 2),
        "conf_before": round(conf_before, 4),
        "conf_after": round(conf_after, 4),
        "conf_delta": round(conf_before - conf_after, 4),
        "voiced_before": round(float(m_c.float().mean()), 4),
        "voiced_after": round(float(m_a.float().mean()), 4),
        "max_delta": round(float(delta.abs().max()), 4),
    }


# ------------------------------------------------------------ 服务侧封装

class VoiceTectEngine:
    """把算法包装成「一次调用处理一条音频」的有状态引擎。

    * 服务启动时 warmup 一次，把 cuDNN 调优成本从首个请求里摘出去；
    * 单卡单例，内部用锁串行化，避免并发请求争显存；
    * 每次调用复用同一个冻结 CREPE，只按请求参数替换 epsilon / num_iter / lambda_stft。
    """

    def __init__(self, cfg: VoiceTectConfig | None = None, device: str | None = None):
        self.cfg = cfg or VoiceTectConfig()
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            # CREPE 的卷积对 cuDNN 算法选择极敏感：默认启发式约 3 s/迭代，调优后 0.25 s/迭代
            torch.backends.cudnn.benchmark = True
        self.extractor = CrepePitchConfidence(self.cfg.crepe_capacity, self.device)
        self.model = VoiceTect(self.cfg, self.extractor, self.device)
        self._lock = threading.Lock()
        self.warmup_seconds: float | None = None
        self.loaded_at = time.time()

    # -- 信息 -------------------------------------------------
    def info(self) -> dict:
        dev_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        return {
            "device": str(self.device),
            "device_name": dev_name,
            "cuda_build": torch.version.cuda,
            "torch": torch.__version__,
            "crepe_capacity": self.cfg.crepe_capacity,
            "chunk_frames": self.cfg.chunk_frames,
            "warmup_seconds": None if self.warmup_seconds is None else round(self.warmup_seconds, 1),
            "defaults": self.cfg.to_dict(),
        }

    # -- 预热 -------------------------------------------------
    def warmup(self) -> float:
        step = self.cfg.chunk_frames * self.cfg.hop_size
        self.warmup_seconds = self.extractor.warmup(step)
        return self.warmup_seconds

    # -- 主流程 -----------------------------------------------
    def process(self, src_path, out_dir, *, epsilon=None, num_iter=None,
                lambda_stft=None, max_seconds=None) -> dict:
        """处理一条音频。

        src_path : 输入音频路径（wav/flac/ogg/mp3）
        out_dir  : 输出目录，会写入 protected.wav 与 report.json
        """
        src_path = Path(src_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        overrides = {}
        if epsilon is not None:
            overrides["epsilon"] = float(epsilon)
        if num_iter is not None:
            overrides["num_iter"] = int(num_iter)
        if lambda_stft is not None:
            overrides["lambda_stft"] = float(lambda_stft)
        call_cfg = replace(self.cfg, **overrides)

        wav01, peak, src_sr = load_audio(src_path, self.cfg.sample_rate)
        duration = wav01.shape[-1] / self.cfg.sample_rate
        if max_seconds is not None and duration > max_seconds:
            raise ValueError(f"音频时长 {duration:.1f}s 超过上限 {max_seconds:.0f}s")

        runner = VoiceTect(call_cfg, self.extractor, self.device)   # 复用冻结 CREPE，仅换超参
        t0 = time.perf_counter()
        with self._lock:
            adv, run_info = runner.protect(wav01, verbose=False)
            report = protection_report(wav01, adv, runner)
        elapsed = time.perf_counter() - t0

        wav_path = out_dir / "protected.wav"
        save_audio(wav_path, adv, peak=peak, sample_rate=self.cfg.sample_rate)

        payload = {
            "method": "voicetect",
            "paper": "Prosody Disruptor for Voice Protection Against Unauthorized Speech Synthesis",
            "input": {
                "filename": src_path.name,
                "duration_sec": round(duration, 2),
                "sample_rate_hz": int(src_sr),
                "channels_used": "mono",
            },
            "parameters": {
                "epsilon": round(call_cfg.epsilon, 6),
                "epsilon_255": round(call_cfg.epsilon * 255, 2),
                "iters": int(call_cfg.num_iter),
                "lambda_energy": call_cfg.lambda_energy,
                "lambda_stft": call_cfg.lambda_stft,
                "tau": call_cfg.tau,
            },
            "metrics": report,
            "runtime": {
                "device": str(self.device),
                "device_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
                "process_sec": round(elapsed, 2),
                "iter_sec": round(run_info["sec"] / max(1, run_info["iters"]), 3),
                "output_sample_rate_hz": self.cfg.sample_rate,
                "preserved_peak": round(peak, 4),
            },
        }
        (out_dir / "report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        payload["files"] = {"wav": str(wav_path), "report": str(out_dir / "report.json")}
        return payload
