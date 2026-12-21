"""单段 v17 实录的参考辅助对齐与解码。只对录音重采样，不读取原水印。"""
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy import signal
from scipy.fft import irfft, rfft
from scipy.ndimage import map_coordinates, median_filter

from .encoder import pn_code
from .wm import PILOT_BITS, PILOT_PATTERN, resolve_polarity

SR = 44100


@dataclass(frozen=True)
class PhaseConfig:
    radius: int = 32
    neighbor_samples: float = 6.0  # USB MIC PRO 实测正负邻峰间距
    min_ppm: int = -10000
    max_ppm: int = 3000
    step_ppm: int = 400
    min_peak: float = 8.0
    min_fraction: float = .75
    pilot: bool = True
    band_hz: tuple[int, int] | None = (1000, 3000)
    compare_unfiltered: bool = False

    def __post_init__(self):
        if self.band_hz is not None and not 0 < self.band_hz[0] < self.band_hz[1] < SR/2:
            raise ValueError("无效的带通频率")
        if not (0 <= self.radius <= 128 and 0 <= self.neighbor_samples <= 32):
            raise ValueError("搜索半径或邻峰补偿超出范围")
        if not (-20000 <= self.min_ppm <= 0 <= self.max_ppm <= 20000 and
                100 <= self.step_ppm <= 2000 and self.min_peak > 0 and 0 < self.min_fraction <= 1):
            raise ValueError("请检查时标搜索和锚点质量参数")


def phase_track(ref, rec, offset, config=PhaseConfig()):
    """在局部窗口内联合搜索时间尺度和延迟。先验来自包络粗定位，不输入载荷。"""
    if len(ref) != 500000 or len(rec) < len(ref)*.97 or ref.ndim != 1 or rec.ndim != 1:
        raise ValueError("相位对齐需要 500000 点单段播放源和完整单声道录音")
    if not np.isfinite(ref).all() or not np.isfinite(rec).all() or not np.isfinite(offset):
        raise ValueError("波形或起点包含无效数据")
    offset = round(offset)
    half = round(.09 * SR)
    k = np.arange(-half, half)
    margin = round(.016 * SR)
    window = signal.windows.tukey(2 * half, .4).astype('f')
    freq = np.fft.rfftfreq(2 * half, 1 / SR)
    band = (freq >= 350) & (freq <= 5500)
    rates = np.arange(config.min_ppm, config.max_ppm + 1, config.step_ppm) / 1e6
    grid = k[None, :] * (1 + rates[:, None])
    left = np.floor(grid).astype(int)
    frac = (grid - left).astype('f')
    points = []
    for t in np.arange(.1, len(ref) / SR - .09, .04):
        center = round(t * SR)
        indices = offset + center + left
        if indices.min() < 0 or indices.max() + 1 >= len(rec):
            continue
        chunk = rec[indices] * (1-frac) + rec[indices+1] * frac
        spec = rfft(window * chunk) * rfft(window * ref[center+k]).conj()
        corr = irfft(spec / (abs(spec) + 1e-9) * band, n=2*half)
        local = np.concatenate((corr[:, -margin:], corr[:, :margin+1]), axis=1)
        i, j = divmod(abs(local).argmax(), local.shape[1])
        confidence = local[i, j] / max(1e-10, np.std(corr[i]))
        points.append((t, (j - margin) * (1 + rates[i]), confidence, rates[i] * 1e6))
    if not points:
        raise ValueError("无可用波形窗口")
    t, lag, confidence, ppm = np.array(points).T
    good = abs(confidence) > config.min_peak
    if (good.mean() < config.min_fraction or good.sum() < 3 or
            np.ptp(t[good]) < .90 * len(ref) / SR or np.max(np.diff(t[good])) > .5):
        raise ValueError("相位峰不可靠，无法进行该诊断")
    # 此处校准取自这组录音的正负邻峰间距。拒绝孤立的错峰。
    lag = lag - config.neighbor_samples * (confidence < 0)
    lag = median_filter(np.interp(t, t[good], lag[good]), size=3)
    index = np.arange(len(ref))
    times = index + offset + np.interp(index / SR, t, lag)
    if times.min() < 0 or times.max() >= len(rec) or np.any(np.diff(times) <= 0):
        raise ValueError("录音覆盖不完整或时间映射异常")
    return times, t, lag, ppm, confidence


@torch.inference_mode()
def shifted_scores(model, rec, times, radius):
    """按 DWT 的奇偶相位和输入极性共享卷积，重排特征后才做 PN 解扩。

    这是快速近似。不同于逐候选整段推理，边界卷积、去均值与归一化统计量共享。
    """
    dec = model.decoder
    if not (getattr(dec, "despread", False) and dec.pool == "bit" and
            model.seg_len == len(times) == 500000 and model.sr == SR):
        raise ValueError("快速解码只支持单段 v17 交织扩频模型")
    device = next(model.parameters()).device
    length = len(times) // 2
    pn, _ = pn_code(length, dec.n_bits, dec.chip)
    pn = pn.to(device)
    n = length // (dec.n_bits * dec.chip) * dec.n_bits * dec.chip
    full = np.r_[times[0] + np.arange(-radius, 0), times, times[-1] + np.arange(1, radius + 2)]
    samples = map_coordinates(rec, [full], order=3)
    v = torch.as_tensor(samples, dtype=torch.float32, device=device)
    v = v - v.mean()
    v = .9 * v / v.abs().max().clamp_min(1e-6)
    params, scores = [], []
    for phase in range(min(2, 2*radius+1)):
        segment = v[phase:phase + 2*(length+radius)]
        ac = model.dwt(segment.view(1, 1, -1))[0]
        for sign in (-1, 1):
            h = dec.blocks(dec.stem(sign*ac)).mean(dim=1)[0]
            shifts = list(range(-radius+phase, radius+1, 2))
            # 每次至多同时解扩八个偏移，限制 CPU 峰值内存。
            views = h.unfold(0, length, 1)[:len(shifts)]
            for batch in views.split(8):
                despread = batch[:, :n] * pn[:n]
                z = despread.reshape(len(batch), -1, dec.n_bits, dec.chip).mean(-1).mean(1)
                scores.append(torch.tanh(dec.bit_mlp(z.unsqueeze(-1)).squeeze(-1)).cpu().numpy())
            params.extend((k, sign) for k in shifts)
    return params, np.concatenate(scores)


def select_candidate(params, scores, pilot=True):
    """先按平均软判决绝对值选候选，再用协议同步字判别比特方向。"""
    confidence = np.mean(np.abs(scores), axis=1)
    chosen = int(confidence.argmax())
    shift, sign = params[chosen]
    soft = scores[chosen]
    raw = (soft > 0).astype(int)
    corrected, flipped = resolve_polarity(soft) if pilot else (soft, False)
    pilot_hits = int(np.sum(np.sign(soft[:PILOT_BITS]) == PILOT_PATTERN)) if pilot else None
    return dict(shift=shift, polarity=sign, confidence=float(confidence[chosen]),
                pilot_hits_before=pilot_hits, pilot_flipped=flipped, raw_bits=raw.tolist(),
                bits=(corrected > 0).astype(int).tolist())


def phase_resample(y, rate, target):
    """统一实录重采样，避免选装库改变相位轨迹。"""
    if rate == target:
        return y
    return signal.resample_poly(y, target, rate).astype(np.float32)


def supports_phase(model, ref, sr):
    decoder = getattr(model, "decoder", None)
    return (sr == SR and len(ref) == getattr(model, "seg_len", None) == 500000
            and getattr(decoder, "despread", False) and decoder.pool == "bit")


def decode_track(model, rec, times, config):
    if config.band_hz is not None:
        sos = signal.butter(3, config.band_hz, fs=SR, btype="bandpass", output="sos")
        rec = signal.sosfiltfilt(sos, rec).astype(np.float32)
    params, scores = shifted_scores(model, rec, times, config.radius)
    return select_candidate(params, scores, config.pilot)


def choose_band(model, rec, times, config):
    """同一条时间轴上比较两个解码器输入，只按模型软判决排序。同分保留固定带通。"""
    filtered = decode_track(model, rec, times, config)
    if not config.compare_unfiltered or config.band_hz is None:
        return dict(filtered, band_hz=config.band_hz, band_policy="fixed")
    plain = decode_track(model, rec, times, replace(config, band_hz=None, compare_unfiltered=False))
    candidates = [dict(filtered, band_hz=config.band_hz), dict(plain, band_hz=None)]
    best = max(candidates, key=lambda item: item["confidence"])
    return dict(best, band_policy="soft_abs_v1", candidates=candidates,
                differing_bits=sum(a != b for a, b in zip(filtered["bits"], plain["bits"])))


def recover_phase(model, ref, rec, offset, config=PhaseConfig()):
    """ref 和 rec 为 44100 Hz 单声道数组。offset 为包络粗对齐起点（采样点）。
    ref 只用于时间定位。返回的 bits 从 rec 解码；调用者另行计分。
    """
    if not supports_phase(model, ref, SR):
        raise ValueError("不支持此模型或参考长度")
    times, t, lag, ppm, quality = phase_track(ref, rec, offset, config)
    result = choose_band(model, rec, times, config)
    return dict(**result, method="phase_local",
                offset_s=float(times[0] / SR), coverage=1.0,
                anchors=int((abs(quality) > config.min_peak).sum()),
                peak_fraction=float(np.mean(abs(quality) > config.min_peak)),
                local_ppm_range=[float(ppm.min()), float(ppm.max())],
                delay_span_ms=float(np.ptp(lag) * 1000 / SR),
                timeline=dict(t_s=t.round(3).tolist(), delay_ms=(lag*1000/SR).round(4).tolist(),
                              ppm=ppm.round().astype(int).tolist(), peak=quality.round(2).tolist()))
