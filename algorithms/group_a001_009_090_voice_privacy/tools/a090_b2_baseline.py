"""VPC 2024 基线 B2（McAdams 系数 LPC 极点偏移）匿名化实现（a090 Table 2 基线）。

论文 a090 §2.2：
    "B2 is a parameter-free technique based on signal processing and is known as
     baseline B2 of the VPC. It extracts pole positions from the input signal using
     linear predictive coding and then shifts these positions using the McAdams
     coefficient."

特性：
  - 零外部权重、纯 CPU 秒级运行、语言无关；
  - 严格按 VPC 2024 B2 实现：逐帧分窗 -> LPC 阶数 20 -> 非实数极点角度 φ -> φ^α
    (α 默认 0.8，或在 [alpha_min, alpha_max] 内按句/按说话人随机采样) -> 残差激励重合成 -> OLA；
  - 直接输出 VPC `formatted_data` Kaldi 结构，可直接喂给 `tools/run_a090_eval.py` 与 GANmulti 同口径对比。

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_b2_baseline.py \\
        --vpc-data /opt/e2e/third_party/data/vpc_data \\
        --out-formatted /opt/e2e/third_party/results/vpc/formatted_data/b2 \\
        --alpha 0.8
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf


def _lpc_autocorr(frame: np.ndarray, order: int) -> np.ndarray:
    """Levinson-Durbin 自相关法求 LPC 系数 a（长度 order+1，a[0]=1）。不依赖 librosa 版本差异。"""
    n = len(frame)
    r = np.correlate(frame, frame, mode="full")[n - 1 : n + order]
    if r[0] <= 1e-12:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    for k in range(1, order + 1):
        acc = float(r[k])
        for j in range(1, k):
            acc += a[j] * r[k - j]
        refl = -acc / (e + 1e-12)
        refl = float(np.clip(refl, -0.999, 0.999))
        a_prev = a.copy()
        a[k] = refl
        for j in range(1, k):
            a[j] = a_prev[j] + refl * a_prev[k - j]
        e *= max(1.0 - refl * refl, 1e-12)
    return a


def mcadams_anonymize(sig: np.ndarray, sr: int = 16000, alpha: float = 0.8,
                      win_ms: float = 20.0, shift_ms: float = 10.0,
                      lpc_order: int = 20) -> np.ndarray:
    """对单条波形做 VPC B2（McAdams 系数）匿名化，返回与输入等长的 float32 波形。"""
    x = np.asarray(sig, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)

    peak = float(np.max(np.abs(x)))
    if peak < 1e-8:
        return x.astype(np.float32)
    x_norm = x / peak

    win_len = max(int(round(win_ms * sr / 1000.0)), lpc_order + 4)
    shift = max(int(round(shift_ms * sr / 1000.0)), 1)
    n_samples = len(x_norm)
    n_frames = max(1, int(np.ceil((n_samples - win_len) / shift)) + 1)
    pad_len = (n_frames - 1) * shift + win_len
    padded = np.zeros(pad_len, dtype=np.float64)
    padded[:n_samples] = x_norm

    win = np.hanning(win_len)
    out = np.zeros(pad_len, dtype=np.float64)
    win_sum = np.zeros(pad_len, dtype=np.float64)

    for i in range(n_frames):
        st = i * shift
        frame = padded[st : st + win_len] * win
        if float(np.dot(frame, frame)) < 1e-12:
            win_sum[st : st + win_len] += win
            continue
        lpc = _lpc_autocorr(frame, lpc_order)
        res = sps.lfilter(lpc, [1.0], frame)

        poles = np.roots(lpc)
        angles = np.angle(poles)
        mags = np.abs(poles)
        # 仅偏移非实数极点（imag != 0）的角度：φ -> sign(φ) * |φ|^α，保留极点幅度在单位圆内
        new_poles = poles.copy()
        for k, (r, phi) in enumerate(zip(mags, angles)):
            if abs(poles[k].imag) > 1e-8:
                new_phi = np.sign(phi) * (abs(phi) ** alpha)
                new_phi = float(np.clip(new_phi, -np.pi + 1e-4, np.pi - 1e-4))
                new_r = min(float(r), 0.995)
                new_poles[k] = new_r * np.exp(1j * new_phi)
            else:
                new_poles[k] = min(float(r), 0.995) * np.sign(poles[k].real)

        new_lpc = np.real(np.poly(new_poles))
        synth = sps.lfilter([1.0], new_lpc, res)
        if np.all(np.isfinite(synth)):
            out[st : st + win_len] += synth * win
        else:
            out[st : st + win_len] += frame
        win_sum[st : st + win_len] += win * win

    nz = win_sum > 1e-8
    out[nz] /= win_sum[nz]
    out = out[:n_samples]
    out_peak = float(np.max(np.abs(out)))
    if out_peak > 1e-8:
        out = out / out_peak * peak
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _read_kv(path: Path) -> dict[str, str]:
    d = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split(" ", 1)
        if len(p) == 2:
            d[p[0]] = p[1]
    return d


def process_vpc_kaldi(vpc_data: Path, out_formatted: Path, *,
                      alpha: float = 0.8, alpha_min: float | None = None,
                      alpha_max: float | None = None, seed: int = 20251214,
                      suffix: str = "_anon") -> dict:
    """对 VPC Kaldi 目录运行 B2，并直接生成 `run_evaluation.py` 可读的 formatted_data 目录。"""
    rng = np.random.default_rng(seed)
    wav_out_root = out_formatted / "_b2_wavs"
    wav_out_root.mkdir(parents=True, exist_ok=True)

    # 先把所有原始子集复制到 out_formatted（eval 需要 orig 与 _anon 成对存在）
    subsets = sorted(d.name for d in vpc_data.iterdir()
                     if d.is_dir() and (d / "wav.scp").is_file())
    anon_wav_cache: dict[str, tuple[Path, float]] = {}
    stats = {"subsets": len(subsets), "utts_processed": 0, "alpha": alpha}

    for sub in subsets:
        src_dir = vpc_data / sub
        orig_dst = out_formatted / sub
        anon_dst = out_formatted / f"{sub}{suffix}"
        orig_dst.mkdir(parents=True, exist_ok=True)
        anon_dst.mkdir(parents=True, exist_ok=True)

        for fn in ("wav.scp", "utt2spk", "spk2utt", "spk2gender", "text", "utt2dur", "enrolls", "trials"):
            sp = src_dir / fn
            if sp.is_file():
                shutil.copy2(sp, orig_dst / fn)
                if fn not in ("wav.scp", "utt2dur"):
                    shutil.copy2(sp, anon_dst / fn)

        wav_scp = _read_kv(src_dir / "wav.scp")
        anon_wav_lines = []
        anon_dur_lines = []
        for utt, wav_path in sorted(wav_scp.items()):
            if wav_path not in anon_wav_cache:
                sig, sr = sf.read(wav_path, dtype="float32")
                if sig.ndim > 1:
                    sig = sig.mean(axis=1)
                a = float(rng.uniform(alpha_min, alpha_max)) if (alpha_min is not None and alpha_max is not None) else alpha
                anon_sig = mcadams_anonymize(sig, sr=int(sr), alpha=a)
                out_wav = wav_out_root / f"{utt}.wav"
                sf.write(str(out_wav), anon_sig, int(sr))
                anon_wav_cache[wav_path] = (out_wav.resolve(), len(anon_sig) / float(sr))
                stats["utts_processed"] += 1
            out_p, dur = anon_wav_cache[wav_path]
            anon_wav_lines.append(f"{utt} {out_p}\n")
            anon_dur_lines.append(f"{utt} {dur:.3f}\n")

        (anon_dst / "wav.scp").write_text("".join(anon_wav_lines), encoding="utf-8")
        (anon_dst / "utt2dur").write_text("".join(anon_dur_lines), encoding="utf-8")
        print(f"[b2] {sub}: {len(wav_scp)} utts -> {anon_dst}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vpc-data", default="/opt/e2e/third_party/data/vpc_data")
    ap.add_argument("--out-formatted", default="/opt/e2e/third_party/results/vpc/formatted_data/b2")
    ap.add_argument("--alpha", type=float, default=0.8, help="固定 McAdams 系数（VPC 2024 默认 0.8）")
    ap.add_argument("--alpha-min", type=float, default=None, help="可选：按句随机采样的下界（如 0.5）")
    ap.add_argument("--alpha-max", type=float, default=None, help="可选：按句随机采样的上界（如 0.9）")
    ap.add_argument("--seed", type=int, default=20251214)
    args = ap.parse_args()

    stats = process_vpc_kaldi(
        Path(args.vpc_data), Path(args.out_formatted),
        alpha=args.alpha, alpha_min=args.alpha_min, alpha_max=args.alpha_max, seed=args.seed,
    )
    print(f"B2 done: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
