"""L3 机理分析（BX-4）：扰动频带能量分布、信道存活率与静音帧补丁暴露度测定。

支持：
1. `--sr 16000|24000` 自适应 8 频带划分（16kHz 专设 4kHz / 6.4kHz 截断分界点）；
2. 单样本模式（`--clean` + `--protected`）与多样本聚合模式（`--manifest` + `--protected-dir`，均值±标准差）；
3. 静音帧噪声模板暴露分析（`l3_silence_exposure.json`）：定量验证原版 Enkidu 为何被 `sg_denoise` 精准击穿，
   以及 Enkidu-Plus 语音能量包络门控后静音帧泄露功率下降 >15 dB。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import Audio, load_audio, read_manifest  # noqa: E402

BANDS_24K = [
    (0, 500), (500, 1000), (1000, 2000), (2000, 4000),
    (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000),
]
BANDS_16K = [
    (0, 300), (300, 1000), (1000, 2000), (2000, 3000),
    (3000, 4000), (4000, 5000), (5000, 6400), (6400, 8000),
]
BANDS = BANDS_24K  # 向后兼容旧引用


def get_bands(sr: int) -> list[tuple[int, int]]:
    if sr == 16000:
        return list(BANDS_16K)
    if sr == 24000:
        return list(BANDS_24K)
    nyq = sr // 2
    edges = np.linspace(0, nyq, 9, dtype=int).tolist()
    return [(edges[i], edges[i + 1]) for i in range(8)]


def band_energy(
    delta: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop: int = 256,
    bands: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    from scipy.signal import stft

    use_bands = bands if bands is not None else get_bands(sr)
    nperseg = min(n_fft, max(16, len(delta)))
    noverlap = max(0, nperseg - min(hop, max(1, nperseg // 4)))
    freqs, _, Z = stft(delta, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    s = np.abs(Z) ** 2
    out = []
    for idx, (lo, hi) in enumerate(use_bands):
        if idx == len(use_bands) - 1:
            mask = (freqs >= lo) & (freqs <= hi)
        else:
            mask = (freqs >= lo) & (freqs < hi)
        out.append(float(s[mask].sum()) if mask.any() else 0.0)
    return np.array(out, dtype=np.float64)


def silence_exposure_analysis(
    clean_wav: np.ndarray,
    prot_wav: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop: int = 256,
    noise_percentile: float = 15.0,
) -> dict:
    """BX-4B：测定受保护语音在静音帧(最低15%能量帧)向谱减降噪器暴露扰动频谱模板的程度。"""
    from scipy.signal import stft

    n = min(len(clean_wav), len(prot_wav))
    c = np.asarray(clean_wav[:n], dtype=np.float32)
    p = np.asarray(prot_wav[:n], dtype=np.float32)
    d = p - c

    nperseg = min(n_fft, max(16, n))
    noverlap = max(0, nperseg - min(hop, max(1, nperseg // 4)))
    _, _, Zc = stft(c, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, _, Zp = stft(p, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, _, Zd = stft(d, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)

    mag_c = np.abs(Zc)
    mag_p = np.abs(Zp)
    mag_d = np.abs(Zd)
    n_frames = mag_c.shape[1]
    k_sil = max(1, int(np.ceil(n_frames * (noise_percentile / 100.0))))
    frame_e = np.sum(mag_c ** 2, axis=0)
    order = np.argsort(frame_e)
    sil_idx = order[:k_sil]
    speech_idx = order[k_sil:] if k_sil < n_frames else order

    # 降噪器从受保护语音静音帧估计出的噪声幅值谱模板 vs 真实植入扰动的平均幅值谱
    est_noise_spec = np.mean(mag_p[:, sil_idx], axis=1)
    true_delta_spec = np.mean(mag_d, axis=1)
    sil_delta_spec = np.mean(mag_d[:, sil_idx], axis=1)

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        a0, b0 = a - a.mean(), b - b.mean()
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        return float(np.dot(a0, b0) / denom) if denom > 1e-12 else 0.0

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0

    sil_pow = float(np.mean(mag_d[:, sil_idx] ** 2))
    sp_pow = float(np.mean(mag_d[:, speech_idx] ** 2))
    sil_db = float(10.0 * np.log10(sil_pow + 1e-20))
    sp_db = float(10.0 * np.log10(sp_pow + 1e-20))
    return {
        "n_frames": int(n_frames),
        "n_silence_frames": int(k_sil),
        "template_pearson_r": round(_pearson(est_noise_spec, true_delta_spec), 4),
        "template_cosine_sim": round(_cos(est_noise_spec, true_delta_spec), 4),
        "silence_delta_pearson_r": round(_pearson(sil_delta_spec, true_delta_spec), 4),
        "silence_delta_power_db": round(sil_db, 2),
        "speech_delta_power_db": round(sp_db, 2),
        "silence_to_speech_delta_db": round(sil_db - sp_db, 2),
    }


def _collect_pairs(args) -> list[tuple[Audio, Audio, str]]:
    pairs: list[tuple[Audio, Audio, str]] = []
    if args.manifest and args.protected_dir:
        mpath = args.manifest
        if not os.path.exists(mpath):
            mpath = os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl")
        rows = read_manifest(mpath)
        if any(r.get("split") == "test" for r in rows):
            rows = [r for r in rows if r.get("split") == "test"]
        if args.limit > 0:
            rows = rows[: args.limit]
        pdir = args.protected_dir if os.path.isabs(args.protected_dir) else os.path.join(ROOT, args.protected_dir)
        for i, r in enumerate(rows):
            c_path = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
            stem = os.path.splitext(os.path.basename(r["path"]))[0]
            cands = [
                os.path.join(pdir, f"{i:02d}_protected.wav"),
                os.path.join(pdir, f"{i:03d}_protected.wav"),
                os.path.join(pdir, f"{stem}_protected.wav"),
                os.path.join(pdir, f"{stem}.wav"),
            ]
            p_path = next((q for q in cands if os.path.exists(q)), None)
            if p_path is None or not os.path.exists(c_path):
                continue
            pairs.append((load_audio(c_path, sr=args.sr), load_audio(p_path, sr=args.sr), stem))
    else:
        if not (args.clean and args.protected):
            raise ValueError("需要提供 --clean 与 --protected，或提供 --manifest 与 --protected-dir")
        pairs.append((load_audio(args.clean, sr=args.sr), load_audio(args.protected, sr=args.sr), "single"))
    if not pairs:
        raise RuntimeError("未匹配到任何 (clean, protected) 音频对，请检查路径与命名")
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="", help="单样本原音路径")
    ap.add_argument("--protected", default="", help="单样本受保护音频路径")
    ap.add_argument("--manifest", default="", help="多样本 manifest 名称或路径（可选）")
    ap.add_argument("--protected-dir", default="", help="多样本受保护音频目录（与 --manifest 配合）")
    ap.add_argument("--limit", type=int, default=30, help="多样本模式最多采样条数")
    ap.add_argument("--sr", type=int, default=CONFIG.out_sr, help="分析采样率：a001 用 24000，a009 用 16000")
    ap.add_argument("--out", default="results/cases/band")
    ap.add_argument("--attacks", default="none,mp3_128,mp3_64,opus_16,resample_16k,resample_8k,lpf_6k4,sg_denoise")
    ap.add_argument("--title-prefix", default="", help="图标题前缀（如 a001 / a009-Baseline / Enkidu-Plus）")
    args = ap.parse_args()

    bands = get_bands(args.sr)
    attacks = [k.strip() for k in args.attacks.split(",") if k.strip()]
    pairs = _collect_pairs(args)

    base_ratios_all = []
    surv_by_atk: dict[str, list[np.ndarray]] = {k: [] for k in attacks}
    total_surv_by_atk: dict[str, list[float]] = {k: [] for k in attacks}
    energy_by_atk: dict[str, list[np.ndarray]] = {k: [] for k in attacks}
    silence_rows = []

    for c, p, tag in pairs:
        n = min(len(c.wav), len(p.wav))
        c_trim = Audio(wav=c.wav[:n].copy(), sr=c.sr)
        p_trim = Audio(wav=p.wav[:n].copy(), sr=p.sr)
        base_delta = p_trim.wav - c_trim.wav
        base = band_energy(base_delta, c.sr, bands=bands)
        base_total = float(base.sum()) + 1e-20
        base_ratios_all.append(base / base_total)

        sil = silence_exposure_analysis(c_trim.wav, p_trim.wav, c.sr)
        sil["id"] = tag
        silence_rows.append(sil)

        for kind in attacks:
            if kind == "none":
                ap_wav, ac_wav = p_trim.wav, c_trim.wav
            else:
                # 同一攻击同时作用在原音与受保护音上再相减，抵消编码器对原音自身的失真
                ap_wav = atk.apply_attack(p_trim, kind).wav
                ac_wav = atk.apply_attack(c_trim, kind).wav
            m = min(len(ap_wav), len(ac_wav), n)
            d = ap_wav[:m] - ac_wav[:m]
            e = band_energy(d, c.sr, bands=bands)
            surv = np.array([float(x / (b + 1e-20)) if b > 1e-18 else 0.0 for x, b in zip(e, base)], dtype=np.float64)
            surv_by_atk[kind].append(surv)
            total_surv_by_atk[kind].append(float(e.sum() / base_total))
            energy_by_atk[kind].append(e)

    base_ratio_mean = np.mean(base_ratios_all, axis=0)
    base_ratio_std = np.std(base_ratios_all, axis=0)

    rows = {}
    for kind in attacks:
        s_arr = np.vstack(surv_by_atk[kind])
        e_arr = np.vstack(energy_by_atk[kind])
        rows[kind] = {
            "band_energy": [float(x) for x in np.mean(e_arr, axis=0)],
            "survival": [round(float(x), 5) for x in np.mean(s_arr, axis=0)],
            "survival_std": [round(float(x), 5) for x in np.std(s_arr, axis=0)],
            "total_survival": round(float(np.mean(total_surv_by_atk[kind])), 5),
            "total_survival_std": round(float(np.std(total_surv_by_atk[kind])), 5),
        }

    sil_summary = {
        "n": len(silence_rows),
        "sr": args.sr,
        "template_pearson_r_mean": round(float(np.mean([r["template_pearson_r"] for r in silence_rows])), 4),
        "template_cosine_sim_mean": round(float(np.mean([r["template_cosine_sim"] for r in silence_rows])), 4),
        "silence_delta_power_db_mean": round(float(np.mean([r["silence_delta_power_db"] for r in silence_rows])), 2),
        "speech_delta_power_db_mean": round(float(np.mean([r["speech_delta_power_db"] for r in silence_rows])), 2),
        "silence_to_speech_delta_db_mean": round(float(np.mean([r["silence_to_speech_delta_db"] for r in silence_rows])), 2),
        "samples": silence_rows,
    }

    os.makedirs(args.out, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    x = np.arange(len(bands))
    labels = [f"{lo/1000:g}k-{hi/1000:g}k" for lo, hi in bands]
    prefix = f"[{args.title_prefix}] " if args.title_prefix else ""

    axes[0].bar(x, base_ratio_mean, yerr=base_ratio_std if len(pairs) > 1 else None,
                color="#4f8cff", capsize=3, alpha=0.9)
    axes[0].set_xticks(x, labels, rotation=40, ha="right")
    axes[0].set_title(f"{prefix}Perturbation Energy Distribution (sr={args.sr} Hz, n={len(pairs)})")
    axes[0].set_ylabel("Energy Ratio")
    axes[0].grid(axis="y", ls=":", alpha=0.5)

    for kind in attacks:
        if kind == "none":
            continue
        mu = np.array(rows[kind]["survival"])
        sd = np.array(rows[kind]["survival_std"])
        line, = axes[1].plot(x, mu, marker="o", lw=1.6, label=f"{kind} ({rows[kind]['total_survival']*100:.1f}%)")
        if len(pairs) > 1:
            axes[1].fill_between(x, np.clip(mu - sd, 0, None), mu + sd, color=line.get_color(), alpha=0.14)
    axes[1].set_xticks(x, labels, rotation=40, ha="right")
    axes[1].axhline(0.5, ls="--", c="gray", lw=1)
    axes[1].set_title(f"{prefix}Post-Attack Sub-band Survival Rate (E_atk / E_clean)")
    axes[1].set_ylabel("Survival Ratio")
    axes[1].grid(axis="y", ls=":", alpha=0.5)
    axes[1].legend(fontsize=8, ncol=2)
    fig.savefig(os.path.join(args.out, "bands.png"), dpi=160)
    plt.close(fig)

    with open(os.path.join(args.out, "bands.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "sr": args.sr,
                "n": len(pairs),
                "bands": bands,
                "base_energy_ratio": [round(float(v), 5) for v in base_ratio_mean],
                "base_energy_ratio_std": [round(float(v), 5) for v in base_ratio_std],
                "rows": rows,
                "silence_exposure_summary": {k: v for k, v in sil_summary.items() if k != "samples"},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(os.path.join(args.out, "l3_silence_exposure.json"), "w", encoding="utf-8") as f:
        json.dump(sil_summary, f, indent=2, ensure_ascii=False)

    print(json.dumps({
        "total_survival": {k: round(v["total_survival"], 4) for k, v in rows.items()},
        "silence_exposure": {k: v for k, v in sil_summary.items() if k != "samples"},
    }, ensure_ascii=False, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
