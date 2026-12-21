"""加分项机理分析:扰动经各信道后的残留谱 vs Bark 掩蔽阈值。

delta_c = channel(x+δ) − channel(x):同信道过"保护版"与"干净版"之差 = 扰动的信道残留。
指标:能量残留率、8 频带能量分布、delta_c 谱相对 Θ(x) 的超出比例(AAC 反向异常的机理线索)。
输出:experiments/channel/<tag>/mechanism.json + fig_mechanism.png
用法:python scripts/channel_mechanism.py --tag r12final
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from src import dsp  # noqa: E402
from scripts.run_channel_eval import MODES, transcode  # noqa: E402
from scripts.run_protected_eval import ROOT  # noqa: E402

SR = 44100


def load_mono(p):
    w, s = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if s != SR:
        import torchaudio.functional as AF
        w = AF.resample(torch.from_numpy(w), s, SR).numpy()
    return w


def band_energy(wav):
    """8 频带相对能量(对数中心 ~100Hz..16kHz)。"""
    from scipy import signal
    f, t, S = signal.spectrogram(wav, SR, nperseg=2048, noverlap=1536)
    edges = np.geomspace(80, 16000, 9)
    e = []
    for i in range(8):
        m = (f >= edges[i]) & (f < edges[i + 1])
        e.append(S[m].sum())
    e = np.array(e)
    return (e / (e.sum() + 1e-12)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r12final")
    args = ap.parse_args()
    exp = ROOT / "experiments" / "main" / args.tag
    ch_dir = ROOT / "experiments" / "channel" / args.tag
    res = json.loads((exp / "result.json").read_text())
    clip = ROOT / "experiments/baseline/clips" / res["clip"]

    x = load_mono(clip)
    x_adv = load_mono(exp / "x_adv.wav")
    n = min(len(x), len(x_adv))
    x, x_adv = x[:n], x_adv[:n]
    delta = x_adv - x

    theta = dsp.bark_masking_threshold(
        torch.from_numpy(x).unsqueeze(0), SR).squeeze(0).numpy()  # (F,T)

    rows = []
    specs = {"原始δ": delta}
    for mode in ["opus32", "mp3_128", "aac128", "rs16"]:
        if mode not in MODES:
            continue
        x_c = load_mono(ch_dir.parent / f"clean_{mode}.wav") if False else None
        # 干净版过信道(现转)
        clean_ch = ch_dir / f"clean_{mode}.wav"
        if not clean_ch.exists():
            transcode(clip, clean_ch, MODES[mode])
        adv_ch = ch_dir / f"adv_{mode}.wav"
        xc = load_mono(clean_ch)
        ac = load_mono(adv_ch)
        m = min(len(xc), len(ac))
        d_c = ac[:m] - xc[:m]
        keep = min(len(delta), len(d_c))
        residual = float(np.linalg.norm(d_c[:keep]) / (np.linalg.norm(delta[:keep]) + 1e-12))
        # 谱相对 Bark 阈值的超出比例
        from scipy import signal
        f_, t_, S = signal.spectrogram(d_c, SR, nperseg=2048, noverlap=1536)
        m2 = min(S.shape[1], theta.shape[1])
        above = float((S[:, :m2] > theta[:S.shape[0], :m2]).mean())
        rows.append({"mode": mode, "energy_residual_ratio": round(residual, 4),
                     "band_dist": [round(v, 4) for v in band_energy(d_c)],
                     "frac_above_bark_threshold": round(above, 4)})
        specs[f"δ@{mode}"] = d_c
        print(rows[-1])

    # 频带分布对照
    rows.insert(0, {"mode": "原始δ", "energy_residual_ratio": 1.0,
                    "band_dist": [round(v, 4) for v in band_energy(delta)],
                    "frac_above_bark_threshold": None})

    # 图:各 δ 的频带能量分布对比
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bands = ["80-123", "123-190", "190-294", "294-455", "455-703",
             "703-1087", "1087-1681", "1681-16000"]
    for i, r in enumerate(rows):
        ax.plot(range(8), r["band_dist"], marker="o",
                label=f"{r['mode']}(残留{r['energy_residual_ratio']})")
    ax.set_xticks(range(8))
    ax.set_xticklabels(bands, rotation=30, fontsize=7)
    ax.set_ylabel("频带能量占比")
    ax.legend(fontsize=7)
    ax.set_title("扰动经信道后的残留:频带能量分布")
    fig.tight_layout()
    fig.savefig(ch_dir / "fig_mechanism.png", dpi=150)
    (ch_dir / "mechanism.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print("图与JSON已保存:", ch_dir)


if __name__ == "__main__":
    main()
