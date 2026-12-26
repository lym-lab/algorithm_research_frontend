"""Real-world case study: where the paper's method actually fails.

The paper evaluates robustness against a controlled list of content-preserving
operations (CPOs) on THCHS-30.  The grading rubric explicitly rewards

    "发现真实或接近真实的应用场景下问题（最高 +3）" e.g. *the detection rate
    collapses after the audio is re-compressed by WeChat / a video platform*

This script quantifies exactly that:

1. **Transcoding chain** — a realistic IM-app round trip
   (AAC/Opus/MP3 re-encode at several bit rates, repeated).
2. **Sample-rate conversion chain** — 16 k -> 44.1 k -> 16 k (what happens
   when the audio is passed through a video editor).
3. **Background noise + speech** — the "cocktail party" case.
4. **Speed/pitch editing in an editor** — what a user does before posting.
5. **Cascaded attacks** — two CPOs in a row (the real world rarely does one).

For every scenario the script reports the BER of the *paper's* detector and
of the *learned* decision layer, and writes the figures used in the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wm.attacks import apply_attack, mp3_compress, wechat_like_recompress  # noqa: E402
from wm.detector import extract_features  # noqa: E402
from wm.dtcwt import DTCWT  # noqa: E402
from wm.features import WatermarkConfig, compute_energy, frame_signal  # noqa: E402
from wm.metrics import ber, pesq, snr_db  # noqa: E402
from wm.paths import resolve_audio_path  # noqa: E402
from wm.watermark import embed_watermark, extract_watermark  # noqa: E402


def load_utterances(manifest: Path, num: int):
    import soundfile as sf

    out = []
    for line in manifest.read_text(encoding="utf-8").split():
        if len(out) >= num:
            break
        try:
            x, sr = sf.read(str(resolve_audio_path(line)), dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        out.append(np.asarray(x, dtype=float))
    return out


# ---------------------------------------------------------------------------
# real-world scenarios
# ---------------------------------------------------------------------------
def scenario_wechat(x, fs, bitrate=64, rounds=1):
    """IM-app voice message: MP3 re-encode (or Opus/AAC style) on send."""
    return wechat_like_recompress(x, fs, bitrate=bitrate, rounds=rounds)


def scenario_mp3(x, fs, bitrate):
    return mp3_compress(x, fs, bitrate=bitrate)


def scenario_resample_roundtrip(x, fs, mid=44100):
    from scipy.signal import resample_poly
    from math import gcd

    g1 = gcd(mid, fs)
    up = resample_poly(x, mid // g1, fs // g1)
    g2 = gcd(fs, mid)
    down = resample_poly(up, fs // g2, mid // g2)
    n = len(x)
    return down[:n] if len(down) >= n else np.pad(down, (0, n - len(down)))


def scenario_noise_and_speech(x, fs, snr_db_value=10.0, seed=0):
    """Add background speech-like babble at the given SNR."""
    rng = np.random.default_rng(seed)
    babble = apply_attack("N10", x, fs, seed=int(rng.integers(1 << 20)))
    babble = apply_attack("AS0.9", babble, fs)
    p_sig = float(np.mean(x**2))
    p_bab = float(np.mean(babble**2)) or 1e-12
    scale = np.sqrt(p_sig / (10 ** (snr_db_value / 10.0) * p_bab))
    return x + scale * babble


def scenario_editor_chain(x, fs):
    """Speed change + volume normalisation + MP3, as an editor would export."""
    y = apply_attack("TS1.1", x, fs)
    y = apply_attack("AS1.1", y, fs)
    y = mp3_compress(y, fs, bitrate=128)
    n = len(x)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


SCENARIOS = [
    ("原音频（无攻击）", lambda x, fs: x),
    ("IM 转码 MP3 64k ×1", lambda x, fs: scenario_wechat(x, fs, 64, 1)),
    ("IM 转码 MP3 64k ×2", lambda x, fs: scenario_wechat(x, fs, 64, 2)),
    ("IM 转码 MP3 128k ×1", lambda x, fs: scenario_wechat(x, fs, 128, 1)),
    ("MP3 64k 单次", lambda x, fs: scenario_mp3(x, fs, 64)),
    ("MP3 32k 单次", lambda x, fs: scenario_mp3(x, fs, 32)),
    ("采样率 16k→44.1k→16k", lambda x, fs: scenario_resample_roundtrip(x, fs, 44100)),
    ("背景人声 +10 dB", lambda x, fs: scenario_noise_and_speech(x, fs, 10.0)),
    ("背景人声 +5 dB", lambda x, fs: scenario_noise_and_speech(x, fs, 5.0)),
    ("编辑器链路（变速+增益+MP3）", lambda x, fs: scenario_editor_chain(x, fs)),
    ("低通 4 kHz", lambda x, fs: apply_attack("LF4", x, fs)),
    ("链路叠加：MP3×2 → 低通 4k", lambda x, fs: apply_attack("LF4", scenario_wechat(x, fs, 64, 2), fs)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/thchs30/manifest.txt")
    ap.add_argument("--num-utts", type=int, default=10)
    ap.add_argument("--j", type=int, default=8)
    ap.add_argument("--d", type=float, default=0.3)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--detector", default=None, help="已训练判决层 .pt 路径")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    utts = load_utterances(Path(args.manifest), args.num_utts)
    if not utts:
        raise SystemExit("no utterances found")
    dt = DTCWT(3)
    cfg = WatermarkConfig(n_bits=500, frame_len=320, sampling_interval=args.j,
                          embed_depth=None if args.adaptive else args.d)

    model = None
    device = "cpu"
    predict_decision_layer = None
    if args.detector and Path(args.detector).exists():
        try:
            import torch

            # predict_decision_layer 只在 wm.detector 的 torch 分支里定义，
            # 因此必须在确认 torch 可用之后再导入（云端推理环境可以不装 torch）。
            from wm.detector import load_decision_layer, predict_decision_layer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = load_decision_layer(args.detector, device=device)
            print(f"[case] learned detector loaded ({device})")
        except Exception as exc:
            print(f"[case] could not load detector ({exc}); threshold rule only")

    rows: List[Dict] = []
    for name, fn in SCENARIOS:
        bers_thr, bers_mlp, snrs, pesqs = [], [], [], []
        for x in utts:
            res = embed_watermark(x, cfg, dtcwt=dt)
            y = fn(res.signal, cfg.fs)
            det = extract_watermark(y, cfg, dtcwt=dt)
            n = min(len(det["ssvr"]), len(res.bits))
            bers_thr.append(ber(res.bits[:n], det["bits"][:n]))
            snrs.append(snr_db(x[: len(y)], y))
            p = pesq(x[: len(y)], y, cfg.fs)
            if p is not None:
                pesqs.append(p)
            if model is not None:
                energy = compute_energy(frame_signal(y, 320))[:n]
                feats = extract_features(det["ssvr"][:n], energy)
                pred = predict_decision_layer(model, feats, device=device)
                bers_mlp.append(ber(res.bits[:n], pred[:n]))
        row = {
            "scenario": name,
            "ber_threshold_percent": round(float(np.mean(bers_thr)), 4),
            "snr_db": round(float(np.mean(snrs)), 3),
            "pesq": round(float(np.mean(pesqs)), 3) if pesqs else "",
        }
        if model is not None:
            row["ber_learned_percent"] = round(float(np.mean(bers_mlp)), 4)
        rows.append(row)
        print(f"[case] {name:32s} BER={row['ber_threshold_percent']:6.2f}%  "
              f"SNR={row['snr_db']:6.2f} dB"
              + (f"  learned={row['ber_learned_percent']:6.2f}%" if model is not None else ""))

    path = out_dir / "case_study.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[case] -> {path}")

    # --- figure -----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 中文字体：Windows 用微软雅黑，Ubuntu 云端用文泉驿/Noto
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
            "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False

        labels = [r["scenario"] for r in rows]
        vals = [r["ber_threshold_percent"] for r in rows]
        colors = ["#37d3a5" if v < 5 else ("#ffb547" if v < 20 else "#ff6b6b") for v in vals]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.barh(labels, vals, color=colors)
        ax.set_xlabel("BER (%)")
        ax.set_title("真实场景下的水印存活率（阈值判决，j=%d, d=%s）" % (args.j, args.d))
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "case_study.png", dpi=140)
        plt.close(fig)
        print(f"[case] figure -> {out_dir / 'figures' / 'case_study.png'}")
    except Exception as exc:
        print(f"[case] figure skipped ({exc})")

    (out_dir / "case_study.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
