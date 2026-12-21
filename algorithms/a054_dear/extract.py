"""单文件水印提取（闭环核心）。

流程：
    读音频 -> 取 mid 声道 -> 重采样至模型 sr -> 分块(与嵌入相同 hop)
    -> peak 归一化 -> Decoder -> 得到每块的软比特 -> 跨块平均 -> 阈值判决
    -> 可选：同步搜索（论文的 de-synchronization 处理）-> 与期望比特比对得 ACC/BER

用法：
    python -m a054_dear.extract --ckpt checkpoints/run/latest.pt --in wm.wav --payload "hello A054"
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Optional

import numpy as np
import torch

from .audio import load_audio, resample, resample_ratio
from .embed import load_model
from .wm import ber, bits_to_text, resolve_polarity, payload_to_bits, shift_signal


@torch.no_grad()
def extract_signal(model, y: np.ndarray, sr: int, device: str = "cuda",
                   hop_ratio: float = 0.5, batch_segs: int = 8,
                   shift: int = 0, n_bits: Optional[int] = None,
                   scale: float = 1.0, pilot: bool = False) -> Dict:
    model_sr = model.sr
    seg_len = model.seg_len
    hop = max(1, int(seg_len * hop_ratio))

    y = np.asarray(y, dtype=np.float32)
    mid = y.mean(axis=1) if (y.ndim == 2 and y.shape[1] > 1) else y.reshape(-1)
    if scale and abs(scale - 1.0) > 1e-6:
        # 时标度补偿（浮点比例，避免取整漂移）
        mid = resample_ratio(mid, float(scale), sr)
    x = resample(mid, sr, model_sr) if sr != model_sr else mid.copy()
    if shift:
        x = shift_signal(x, int(shift))
    n = len(x)
    if n <= seg_len:
        n_seg = 1
    else:
        n_seg = int(np.ceil((n - seg_len) / hop)) + 1
    padded_len = (n_seg - 1) * hop + seg_len
    xp = np.zeros(padded_len, dtype=np.float32)
    xp[:n] = x
    soft = []
    for s in range(0, n_seg, batch_segs):
        idx = list(range(s, min(s + batch_segs, n_seg)))
        segs = []
        for i in idx:
            seg = xp[i * hop: i * hop + seg_len]
            mu = float(seg.mean())
            z = seg - mu
            peak = float(np.abs(z).max())
            z = z * ((0.9 / peak) if peak > 1e-6 else 1.0)
            segs.append(torch.from_numpy(z.astype(np.float32)))
        bx = torch.stack(segs).unsqueeze(1).to(device)
        soft.append(model.decoder(model.dwt(bx)[0]).cpu().numpy())
    soft = np.concatenate(soft, axis=0)                # (n_seg, K)
    mean_soft = soft.mean(axis=0)                      # 跨块平均（多块投票）
    flipped = False
    if pilot:
        # 用前 PILOT_BITS 位同步字判定整体极性；只在嵌入端确实写了同步字时才启用，
        # 否则对随机比特串有 ~3.7% 的误翻转风险（见 src/wm.py: resolve_polarity）。
        mean_soft, flipped = resolve_polarity(mean_soft)
    bits_pm1 = np.where(mean_soft > 0, 1.0, -1.0)
    info = {
        "segments": int(n_seg),
        "soft": mean_soft.tolist(),
        "bits": [int(b > 0) for b in mean_soft],
        "confidence": float(np.abs(mean_soft).mean()),
        "polarity_flipped": flipped,
        "agnostic_text": bits_to_text(bits_pm1),
    }
    if n_bits:
        info["bits"] = info["bits"][:n_bits]
        info["soft"] = info["soft"][:n_bits]
    return info


SCALES = (1.0, 0.9, 1.1, 0.95, 1.05, 0.85, 1.15, 1.2, 1.25)
# 真实翻录实测的时标漂移在 60~1000 ppm（见 docs/06），旧的精细段只覆盖 ±200 ppm，
# 根本扫不到。这里改成"对数式三级尺度扫描"，覆盖 ±3000 ppm。
COARSE_PPM = 500.0      # 一级步长 5e-4
MID_PPM = 50.0          # 二级步长 5e-5
FINE_PPM = 5.0          # 三级步长 5e-6
SPAN_PPM = 3000.0       # 总覆盖 ±3000 ppm
WIDE_SCALES = tuple(round(0.80 + 0.01 * i, 2) for i in range(46))   # 0.80~1.25，步长 1%
# 实测结论：**这个 1% 步长的宽网格不work**，默认关闭（wide_scale=False）。
# 原因是 PN 解扩的尺度捕获带极窄：对变速 x1.1 做精确补偿时，
#   补偿比例误差 0.01% → 86%，0.1% → 49%，1% → 56%（与随机无异）。
# 捕获带只有约 0.01~0.05%，1% 的网格根本落不进主瓣，粗扫看不到峰。
# 要做宽范围尺度搜索，必须 ~0.02% 步长（±25% 约 2000 个假设），
# 按 11 s 前缀解码 ~50 ms 算约 100 s/条——离线取证可行，实时不可行。
# 水印本身对变速是鲁棒的（精确补偿后 100%），受限的是盲搜索，不是水印。



def _score(info: Dict, expected_bits) -> float:
    if expected_bits is not None:
        return ber(np.array(info["soft"]), expected_bits)[0]
    return float(info.get("confidence", 0.0)) * 100.0


def _extract_shifted(model, y, sr, shift, scale, n_bits, device):
    if shift >= 0:
        z = np.concatenate([np.zeros(shift, dtype=np.float32), y])[: len(y)]
    else:
        z = y[-shift:]
    return extract_signal(model, z, sr, device=device, n_bits=n_bits, scale=scale)


@torch.no_grad()
def extract_with_sync(model, y: np.ndarray, sr: int, expected_bits=None,
                     device: str = "cuda", max_shift: int = 2400,
                     coarse: int = 20, scales=SCALES,
                     fine_scale: bool = True, fine_steps: int = 12,
                     search_seconds: float = 15.0, verbose: bool = False,
                     wide_scale: bool = False, pilot: bool = False) -> Dict:
    """"时标度 + 平移"二维同步搜索（三级尺度 × 平移）。

    真实翻录会同时带来两个问题：
      * 时标度（时钟漂移、变速、驱动重采样）：实测 60~1000 ppm，
        即 1e-4~1e-3 量级。1 ms 的错位在 11 s 段内累积到 44 个采样点，
        已经跨过 3 个码片（chip=8 系数点 = 16 音频样本），解扩相位全错。
      * 平移（链路延迟、房间直达声时延、编码器延迟）。

    搜索顺序：一级尺度(±3000 ppm, 步长 500 ppm) → 平移粗扫 → 二级尺度(±500 ppm,
    步长 50 ppm) → 三级尺度(±50 ppm, 步长 5 ppm) → 平移精扫。
    尺度与平移在**前 search_seconds 秒的片段**上搜索（PN 码是前缀一致的，
    截断解码与全长解码等价），最后用全长解码确认，避免几十次全长解码。
    """
    k = model.sr / sr
    n_bits = len(expected_bits) if expected_bits is not None else None
    n_head = max(int(search_seconds * sr), 1)

    def shifted(yr, sh):
        if sh >= 0:
            return np.concatenate([np.zeros(sh, dtype=np.float32), yr])[: len(yr)]
        return yr[-sh:]

    def evaluate(yr, sh, full=False):
        z = shifted(yr, sh) if sh else yr
        if not full:
            z = z[:n_head]
        info = extract_signal(model, z, sr, device=device, n_bits=n_bits, scale=1.0,
                              pilot=pilot)
        return _score(info, expected_bits), info

    def at_scale(sc):
        return resample_ratio(y, sc, sr) if abs(sc - 1.0) > 1e-9 else y

    # ---- 零级：宽尺度粗扫（±25%，10 档对数网格）----
    # 原文的同步范围只有 ±8/44100 ≈ ±181 ppm；实测翻录漂移 60~1000 ppm 就已出界。
    # 而变速 / 驱动重采样这类攻击可达 ±10%，只在 ±3000 ppm 内搜索必然失锁
    # （实测 Speed x1.1 无补偿 50%、精确补偿 100%）。这一级把可覆盖范围扩到 [0.80, 1.25]，
    # 代价只有 10 次前缀解码；选中的尺度再交给下面的一级做精细扫描。
    best = None
    center = 1.0
    if wide_scale:
        scored0 = []
        for sc in WIDE_SCALES:
            a, info = evaluate(at_scale(sc), 0)
            scored0.append((a, sc, info))
        scored0.sort(key=lambda t: -t[0])
        center = scored0[0][1]
        best = {"acc": scored0[0][0], "shift": 0, "scale": center, "info": scored0[0][2]}
        if verbose:
            print(f"  [sync] L0 wide scale={center:.3f} acc={best['acc']:.2f}", flush=True)

    # ---- 一级：尺度粗扫（±3000 ppm，围绕零级的最优尺度）----
    cand = sorted({round(center * (1.0 + p * 1e-6), 9)
                   for p in np.arange(-SPAN_PPM, SPAN_PPM + 1e-9, COARSE_PPM)})
    scored = []
    for sc in cand:
        a, info = evaluate(at_scale(sc), 0)
        scored.append((a, sc, info))
    scored.sort(key=lambda t: -t[0])
    if best is None or scored[0][0] > best["acc"]:
        best = {"acc": scored[0][0], "shift": 0, "scale": scored[0][1], "info": scored[0][2]}
    if verbose:
        print(f"  [sync] L1 scale={best['scale']:.6f} acc={best['acc']:.2f}", flush=True)

    # ---- 平移粗扫（在最优尺度上）----
    yr = at_scale(best["scale"])
    shifts = {0}
    for sh in range(coarse, max_shift + 1, max(coarse, 20)):
        shifts.add(sh); shifts.add(-sh)
    for sh in sorted(shifts):
        a, info = evaluate(yr, int(round(sh * k)))
        if a > best["acc"]:
            best = {"acc": a, "shift": sh, "scale": best["scale"], "info": info}

    # ---- 二级 / 三级：尺度细化 ----
    if fine_scale:
        for step_ppm, span_ppm in ((MID_PPM, COARSE_PPM), (FINE_PPM, MID_PPM)):
            base_sc, base_sh = best["scale"], best["shift"]
            n = int(round(span_ppm / step_ppm))
            for i in range(-n, n + 1):
                sc = round(base_sc * (1.0 + i * step_ppm * 1e-6), 9)
                zr = at_scale(sc)
                for d in (-40, -20, 0, 20, 40):
                    a, info = evaluate(zr, int(round((base_sh + d) * k)))
                    if a > best["acc"]:
                        best = {"acc": a, "shift": base_sh + d, "scale": sc, "info": info}

    # ---- 全长解码确认 ----
    yr = at_scale(best["scale"])
    final = None
    for d in (0, -3, 3):
        shift = best["shift"] + d
        a, info = evaluate(yr, int(round(shift * k)), full=True)
        if final is None or a > final["acc"]:
            final = {"acc": a, "shift": shift, "scale": best["scale"], "info": info}
    if verbose:
        print(f"  [sync] final scale={final['scale']:.6f} shift={final['shift']} "
              f"acc={final['acc']:.2f}", flush=True)
    return final



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--payload", default=None, help="用于校验的原始载荷；缺省则只看盲提取文本")
    ap.add_argument("--key", default="A054-DeAR")
    ap.add_argument("--n-bits", type=int, default=None)
    ap.add_argument("--sync", action="store_true", help="开启同步搜索（慢）")
    ap.add_argument("--max-shift", type=int, default=2400)
    ap.add_argument("--no-fine-scale", action="store_true", help="跳过精细时钟漂移补偿（更快）")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="已知时标度（播放速度因子），如 1.1 倍速播放后传 0.9091；"
                         "给出后可跳过二维搜索，速度提升百倍")
    ap.add_argument("--shift", type=int, default=0, help="已知平移量（样本）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, cfg = load_model(args.ckpt, args.device)
    n_bits = args.n_bits or cfg["n_bits"]
    y, sr = load_audio(args.inp, sr=None, mono=False)

    if (args.scale != 1.0 or args.shift) and args.payload:
        exp = payload_to_bits(args.payload, n_bits, key=args.key)
        info = extract_signal(model, y, sr, device=args.device, n_bits=n_bits,
                              shift=args.shift, scale=args.scale)
        acc, br = ber(np.array(info["soft"]), exp)
        res = {"acc": acc, "ber": br, "verified": bool(acc >= 90.0),
               "text": info["agnostic_text"], "confidence": info["confidence"],
               "scale": args.scale, "shift": args.shift}
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.sync and args.payload:
        exp = payload_to_bits(args.payload, n_bits, key=args.key)
        best = extract_with_sync(model, y, sr, exp, device=args.device,
                                 max_shift=args.max_shift, fine_scale=not args.no_fine_scale)
        res = {"best_acc": best["acc"], "best_shift": best["shift"],
               "best_scale": best.get("scale", 1.0),
               "text": best["info"]["agnostic_text"], "confidence": best["info"]["confidence"]}
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    info = extract_signal(model, y, sr, device=args.device, n_bits=n_bits)
    res = {"text": info["agnostic_text"], "confidence": info["confidence"],
           "segments": info["segments"]}
    if args.payload:
        exp = payload_to_bits(args.payload, n_bits, key=args.key)
        acc, br = ber(np.array(info["soft"]), exp)
        res.update({"expected": args.payload, "acc": acc, "ber": br,
                    "verified": bool(acc >= 90.0)})
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
