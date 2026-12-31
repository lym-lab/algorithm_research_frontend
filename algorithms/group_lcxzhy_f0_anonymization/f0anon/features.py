# -*- coding: utf-8 -*-
"""特征工具：读音频、BN（B6 VQ 前 256 维瓶颈）、x-vector（ECAPA）、F0 提取（ParSelmouth / YAAPT）。"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

from .config import SR, ECAPA_DIR, SA_YAAPT_DIR


def read_wav(path, sr=SR):
    w, s = sf.read(path, dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if s != sr:
        import torchaudio
        w = torchaudio.functional.resample(torch.from_numpy(w)[None], s, sr).squeeze(0).numpy()
    return w.astype(np.float32)


def extract_f0_parselmouth(wav, sr=SR, time_step=0.01, floor=60, ceiling=500):
    """Praat 自相关法 F0，返回 (T,) Hz，0=清音，10 ms 帧移。用于源语音 F0 统计。"""
    import parselmouth
    w = np.asarray(wav, dtype=np.float32)
    T = int(np.floor(len(w) / (sr * time_step))) + 1
    snd = parselmouth.Sound(w, sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=time_step, pitch_floor=floor, pitch_ceiling=ceiling,
                            silence_threshold=0.03, voicing_threshold=0.45, octave_cost=0.01)
    f0 = np.zeros(T, dtype=np.float32)
    sel = pitch.selected_array["frequency"]
    n = min(T, len(sel))
    f0[:n] = sel[:n]
    f0[f0 > ceiling] = 0.0
    return f0


class PreVQBNExtractor:
    """B6 基模 BN（bn_tdnnf_600h_vq_64）在 VQ 量化之前的 256 维瓶颈（VQLayer 的输入）。

    与 F0 回归器训练时的缓存特征一致：20 ms 一帧、256 维；
    F0 回归器输入仍需按训练时的逐维全局均值/标准差标准化（见 pipeline）。
    """

    def __init__(self, device="cpu", bn_extractor=None):
        self.device = device
        self._cap = {}
        if bn_extractor is None:
            # 延迟导入，避免 features 模块在加载 SA-toolkit 之前触发
            from .vocoder import load_hifigan
            bn_extractor = load_hifigan(device).bn_extractor
        self.model = bn_extractor
        self.model.eval()
        layer = self.model.tdnnfs[-2].tdnn.bottleneck_func
        layer.register_forward_pre_hook(lambda mod, inp: self._cap.__setitem__("x", inp[0].detach()))

    @torch.no_grad()
    def __call__(self, wav):
        """wav: (L,) float32 -> (T, 256) float32，约 20 ms 一帧（VQ 前）"""
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(self.device)
        self.model.extract_bn(x)
        return self._cap["x"][0].float().cpu().numpy()


def smooth_f0(f0, med=5, min_gap=4, min_len=3):
    """F0 轨迹后处理（10 ms 帧，0=清音）：去短清音/短浊音孤岛 + 补短顿挫 + 中值平滑。

    回归器逐帧独立预测难免有毛刺和清浊抖动，直接喂给声码器会产生咔哒和沙哑；
    这里删掉 <min_len 帧(30 ms)的浊音孤岛、填补 <=min_gap 帧(40 ms)的清音缝、
    对浊音帧做 med 帧(50 ms)中值滤波，可显著改善可懂度（不改音高走势）。
    """
    x = np.asarray(f0, dtype=np.float32)
    T = len(x)
    v = x > 0
    out = np.zeros(T, dtype=np.float32)
    # 1) 去掉太短的浊音段
    i = 0
    while i < T:
        if not v[i]:
            i += 1
            continue
        j = i
        while j < T and v[j]:
            j += 1
        if j - i >= min_len:
            out[i:j] = x[i:j]
        i = j
    # 2) 填补太短的清音缝（log 域线性插值）
    i = 0
    while i < T:
        if out[i] > 0:
            i += 1
            continue
        j = i
        while j < T and out[j] == 0:
            j += 1
        if i > 0 and j < T and (j - i) <= min_gap:
            a, b = np.log(out[i - 1]), np.log(out[j])
            out[i:j] = np.exp(np.linspace(a, b, j - i + 2)[1:-1])
        i = j
    # 3) 浊音中值滤波
    sm = out.copy()
    for k in np.where(out > 0)[0]:
        lo, hi = max(0, k - med // 2), min(T, k + med // 2 + 1)
        vals = out[lo:hi]
        vals = vals[vals > 0]
        if len(vals):
            sm[k] = np.median(vals)
    return sm


class ECAPAVerifier:
    """ECAPA-TDNN 说话人嵌入（192 维），仅用于报告源/匿名说话人余弦相似度（不再作为回归器输入）。"""

    def __init__(self, device="cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        self.device = device
        self.cls = EncoderClassifier.from_hparams(
            source=ECAPA_DIR, savedir=ECAPA_DIR,
            run_opts={"device": device}, local_strategy=LocalStrategy.COPY)
        self.cls.eval()

    @torch.no_grad()
    def __call__(self, wav, sr=SR):
        import torchaudio
        t = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(self.device)
        if sr != SR:
            t = torchaudio.functional.resample(t, sr, SR)
        return self.cls.encode_batch(t, normalize=False).squeeze().float().cpu().numpy()


_YAAPT = {}


def extract_f0_yaapt(wav):
    """YAAPT（SA-toolkit torch 版）F0，返回 (T,) Hz，0=清音；用于度量输出语音 F0。"""
    if "fn" not in _YAAPT:
        if SA_YAAPT_DIR not in sys.path:
            sys.path.insert(0, SA_YAAPT_DIR)
        import yaapt
        _YAAPT["fn"] = yaapt.yaapt
    opts = {"frame_length": 35.0, "frame_space": 10.0, "tda_frame_length": 25.0,
            "f0_min": 60.0, "f0_max": 500.0, "nccf_thresh1": 0.3,
            "fft_length": 8192.0, "sr": 16000.0}
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
    p = _YAAPT["fn"](x, dict(opts))
    return p[0].detach().cpu().numpy().astype(np.float32)
