"""加分实验：真实平台处理链 vs 论文的实验室压缩，以及一个改进方案。

对应加分项四层（按层级累积）：
  1. 发现问题  论文的鲁棒性实验用的是高保真神经编解码器和轻度 DSP 攻击；
               真实社交平台是低码率 + 低采样率 + 响度归一化，完全不同的链路。
  2. 实验证明  用同一批音频、同一个水印，跑完整条平台链路，量化存活率。
  3. 机理分析  检测阈值是绝对值，而潜空间投影与信号幅度成正比；
               增益一变，余量直接被吃掉；低采样率再砍掉高频分量。
  4. 改进验证  检测前把音频归一到校准集的平均 RMS，再看存活率是否回升。

"平台链路"用 PyAV 真实编码再解码，不是拿数字模拟：
  MP3 / AAC / AMR-NB（微信语音用的编解码器）/ Opus / 重采样 / 增益（响度归一化的本质）。

用法：
    python server/bonus_chain.py --out results/a040_bonus
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service, lm  # noqa: E402
from common import load_audio_any  # noqa: E402

# (名称, 编码器, 码率, 编码采样率)。采样率 None 表示保持原采样率。
PLATFORM_CHAINS = [
    ("mp3_128k", "libmp3lame", 128_000, None),
    ("mp3_64k", "libmp3lame", 64_000, None),
    ("mp3_32k", "libmp3lame", 32_000, None),
    ("aac_64k", "aac", 64_000, None),
    ("aac_32k", "aac", 32_000, None),
    ("opus_24k", "libopus", 24_000, None),
    ("amr_nb_12k2", "libopencore_amrnb", 12_200, 8000),   # 微信语音
    ("resample_8k", None, 0, 8000),                        # 8 kHz 往返
    ("gain_0.5", None, 0, None),                           # 响度归一化（衰减）
    ("gain_0.25", None, 0, None),
]

CONTAINER = {"libmp3lame": "mp3", "aac": "m4a", "libopus": "opus",
             "libopencore_amrnb": "amr"}


def encode_roundtrip(wav: torch.Tensor, sr: int, codec: str, bitrate: int,
                     enc_sr: int | None) -> torch.Tensor:
    """真实编码再解码，返回与输入同采样率的 (1, T)。"""
    import av

    target_sr = enc_sr or sr
    x = torchaudio.functional.resample(wav, sr, target_sr) if target_sr != sr else wav

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.wav"
        dst = Path(tmp) / f"out.{CONTAINER[codec]}"
        torchaudio.save(str(src), x, target_sr)

        with av.open(str(src)) as cin, av.open(str(dst), "w") as cout:
            istream = cin.streams.audio[0]
            ostream = cout.add_stream(codec, rate=target_sr)
            ostream.bit_rate = bitrate
            try:
                ostream.codec_context.layout = av.AudioLayout("mono")
            except Exception:
                pass
            for frame in cin.decode(istream):
                for pkt in ostream.encode(frame):
                    cout.mux(pkt)
            for pkt in ostream.encode():
                cout.mux(pkt)

        out, out_sr = load_audio_any(dst)

    if out_sr != sr:
        out = torchaudio.functional.resample(out, out_sr, sr)
    n = min(out.shape[-1], wav.shape[-1])
    return out[:, :n]


def apply_chain(wav: torch.Tensor, sr: int, name: str) -> torch.Tensor:
    for cname, codec, bitrate, enc_sr in PLATFORM_CHAINS:
        if cname != name:
            continue
        if name == "resample_8k":
            x = torchaudio.functional.resample(wav, sr, 8000)
            return torchaudio.functional.resample(x, 8000, sr)
        if name.startswith("gain_"):
            return wav * float(name.split("_")[1])
        return encode_roundtrip(wav, sr, codec, bitrate, enc_sr)
    raise ValueError(f"未知链路 {name}")


def reference_rms(files, seconds: float = 5.0) -> float:
    """校准集的平均 RMS，作为检测前归一化的目标。"""
    vals = []
    for f in files:
        try:
            wav, sr = load_audio_any(Path(f))
        except Exception:
            continue
        wav = wav[:, : int(sr * seconds)]
        vals.append(float(wav.pow(2).mean().sqrt()))
    return float(np.mean(vals)) if vals else 1.0


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", nargs="+", default=[str(root / "data" / "test"),
                                                      str(root / "data" / "wild")])
    ap.add_argument("--calib_dir", default=str(root / "data" / "calib"))
    ap.add_argument("--out", default=str(root / "results" / "a040_bonus"))
    ap.add_argument("--view", default="snac_24")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--target_sdr", type=float, default=42.0)
    ap.add_argument("--steps", type=int, default=150)
    args = ap.parse_args()

    svc = A040Service()
    wm = svc.get_model(args.view, "cluster", 1.5, 1.5, args.steps, args.target_sdr)

    ref = reference_rms(lm.list_audio_files(args.calib_dir, recursive=True), args.seconds)
    print(f"校准集平均 RMS = {ref:.4f}（检测前归一化的目标）")

    files = []
    for d in args.audio_dir:
        files += [(d, p) for p in lm.list_audio_files(d, recursive=True)]
    if not files:
        print("没有音频", file=sys.stderr)
        return 2
    print(f"{len(files)} 条音频 × {len(PLATFORM_CHAINS)} 条平台链路")

    rows = []
    t0 = time.time()
    for idx, (group, path) in enumerate(files, 1):
        wav, sr = load_audio_any(Path(path))
        wav = wav[:, : int(sr * args.seconds)]
        try:
            marked, _ = wm.embed(wav, sr)
        except Exception as exc:
            print(f"  跳过 {Path(path).name}: {type(exc).__name__}: {exc}")
            continue
        msr = int(wm.wm_sr)

        clean_score = float(np.median(list(wm.margins(wav, sr).values())))
        marked_score = float(np.median(list(wm.margins(marked, msr).values())))
        line = f"  [{idx}/{len(files)}] {Path(path).name[:26]:<26} clean={clean_score:+.2f} marked={marked_score:+.2f}"

        for cname, *_ in PLATFORM_CHAINS:
            try:
                att = apply_chain(marked, msr, cname)
            except Exception as exc:
                print(f"    链路 {cname} 失败：{type(exc).__name__}: {exc}")
                continue
            raw = float(np.median(list(wm.margins(att, msr).values())))

            # 改进：检测前把 RMS 归一到校准集参考值
            rms = float(att.pow(2).mean().sqrt().clamp_min(1e-8))
            normed = float(np.median(list(wm.margins(att * (ref / rms), msr).values())))

            rows.append({
                "group": Path(group).name, "file": Path(path).name, "chain": cname,
                "clean_score": round(clean_score, 6), "marked_score": round(marked_score, 6),
                "attacked_score": round(raw, 6), "attacked_score_normalized": round(normed, 6),
                "detected": raw > 0, "detected_normalized": normed > 0,
                "clean_detected": clean_score > 0,
            })
            line += f" {cname}={raw:+.2f}/{normed:+.2f}"
        print(line)

    if not rows:
        print("没有有效结果", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for cname, *_ in PLATFORM_CHAINS:
        rs = [r for r in rows if r["chain"] == cname]
        if not rs:
            continue
        summary.append({
            "chain": cname, "n": len(rs),
            "survival": round(sum(r["detected"] for r in rs) / len(rs), 4),
            "survival_normalized": round(sum(r["detected_normalized"] for r in rs) / len(rs), 4),
            "fpr": round(sum(r["clean_detected"] for r in rs) / len(rs), 4),
            "mean_margin": round(float(np.mean([r["attacked_score"] for r in rs])), 4),
            "mean_margin_normalized": round(float(np.mean([r["attacked_score_normalized"] for r in rs])), 4),
        })
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n=== 平台链路存活率（原方法 vs 检测前归一化）===")
    print(f"{'链路':<16}{'n':>4}{'原方法':>9}{'改进后':>9}{'余量':>9}{'改进余量':>10}")
    for s in summary:
        print(f"{s['chain']:<16}{s['n']:>4}{s['survival']:>9.3f}{s['survival_normalized']:>9.3f}"
              f"{s['mean_margin']:>9.3f}{s['mean_margin_normalized']:>10.3f}")
    print(f"误判率（干净音频被判为有水印）：{summary[0]['fpr']:.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [s["chain"] for s in summary]
        x = np.arange(len(names))
        w = 0.38
        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.bar(x - w / 2, [s["survival"] for s in summary], w, label="original", color="#3b6ea5")
        ax.bar(x + w / 2, [s["survival_normalized"] for s in summary], w,
               label="with RMS normalization before detection", color="#4f9d69")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel("survival rate")
        ax.set_ylim(0, 1.1)
        ax.axhline(1.0, color="#999999", lw=0.8, ls="--")
        ax.set_title("Latent-Mark survival under real platform chains")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "chain_survival.png", dpi=140)
        plt.close(fig)
        print(f"\n图已写入 {out}/chain_survival.png")
    except Exception as exc:
        print(f"画图失败：{type(exc).__name__}: {exc}")

    print(f"耗时 {time.time() - t0:.1f}s，结果目录 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
