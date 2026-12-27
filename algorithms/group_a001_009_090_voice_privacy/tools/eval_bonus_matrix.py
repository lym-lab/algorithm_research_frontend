"""BX-2（L2 +4）：三篇横向（a001 / a009 M0..M3 / a090）× 12 种社交信道与谱减降噪控制变量评测矩阵。

核心优势：
- 直接读取 P0 / BX-6 已落盘的受保护 `.wav` 音频施加攻击并统一打分（无需重跑 500 步 PGD 反传！）；
- 统一跨流派可比指标：ECAPA `SECS_after`、`ASV_Reject@0.3706`（标定阈值）与 `ASV_Reject@0.2922`（论文阈值），
  可选 `Whisper_WER`、可选 `YourTTS Clone_SIM`；
- 支持逐 (method, attack) 断点落盘，自动生成图 B1（剪刀差柱状图 + Opus 码率梯度折线图）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core import attacks as atk  # noqa: E402
from src.core.io import Audio, load_audio, manifest_sha256, read_manifest  # noqa: E402
from src.core.metrics import SpeakerEmbedder, mean, wer  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402

CAL_ECAPA_THRESH = 0.3706
PAPER_ECAPA_THRESH = 0.2922

DEFAULT_ATTACKS = (
    "none,mp3_128,mp3_64,aac_128,opus_64,opus_32,opus_24,opus_16,opus_8,"
    "resample_8k,lpf_6k4,sg_denoise"
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _resolve_manifest_rows(manifest: str, limit: int) -> tuple[list[dict], str]:
    p = manifest if os.path.exists(manifest) else os.path.join(ROOT, "data", "manifests", f"{manifest}.jsonl")
    rows = read_manifest(p)
    if any(r.get("split") == "test" for r in rows):
        rows = [r for r in rows if r.get("split") == "test"]
    if limit > 0:
        rows = rows[:limit]
    return rows, manifest_sha256(p)


def _match_pairs_from_dir(rows: list[dict], prot_dir: str) -> list[tuple[str, str, str]]:
    """按编号 (00_protected.wav) 或文件主名 (<stem>.wav) 将干净音频与受保护音频配对。"""
    pdir = Path(prot_dir if os.path.isabs(prot_dir) else os.path.join(ROOT, prot_dir))
    if not pdir.exists():
        return []
    wav_index = {q.stem: str(q) for q in pdir.rglob("*.wav")}
    pairs: list[tuple[str, str, str]] = []
    for i, r in enumerate(rows):
        c_path = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        if not os.path.exists(c_path):
            continue
        stem = Path(r["path"]).stem
        cand_keys = [
            f"{i:02d}_protected",
            f"{i:03d}_protected",
            f"{stem}_protected",
            stem,
        ]
        p_path = None
        for k in cand_keys:
            if k in wav_index:
                p_path = wav_index[k]
                break
        if p_path:
            pairs.append((stem, c_path, p_path))
    return pairs


def _match_a090_kaldi(orig_dir: str, anon_dir: str, limit: int) -> list[tuple[str, str, str]]:
    """从 Kaldi 目录的 wav.scp 配对原音与匿名音。"""
    def _scp(d: str) -> dict[str, str]:
        p = Path(d) / "wav.scp"
        if not p.exists():
            return {}
        m = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                m[parts[0]] = parts[1]
        return m

    om = _scp(orig_dir)
    am = _scp(anon_dir)
    pairs = []
    for u in sorted(om):
        if u in am and os.path.exists(om[u]) and os.path.exists(am[u]):
            pairs.append((u, om[u], am[u]))
            if limit > 0 and len(pairs) >= limit:
                break
    return pairs


def plot_bonus_l2_figures(results: dict, out_dir: str) -> list[str]:
    """生成图 B1：左/单图1为 8 主信道隐私存活率剪刀差，图2为 Opus 码率梯度曲线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    methods = list(results.get("methods", {}).keys())
    if not methods:
        return []
    saved: list[str] = []

    main_ch = ["none", "mp3_128", "mp3_64", "aac_128", "opus_16", "resample_8k", "lpf_6k4", "sg_denoise"]
    avail_main = [c for c in main_ch if any(c in results["methods"][m] for m in methods)]
    opus_ladder = ["none", "opus_64", "opus_32", "opus_24", "opus_16", "opus_8"]
    avail_opus = [c for c in opus_ladder if any(c in results["methods"][m] for m in methods)]

    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4f46e5"]

    # Figure B1-A: 8-channel grouped bar / scissors plot
    if avail_main:
        fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
        x = np.arange(len(avail_main))
        bw = min(0.78 / max(1, len(methods)), 0.22)
        for idx, m in enumerate(methods):
            ys = [
                results["methods"][m].get(c, {}).get("asv_reject_cal", 0.0) * 100.0
                for c in avail_main
            ]
            offset = (idx - (len(methods) - 1) / 2.0) * bw
            ax.bar(x + offset, ys, width=bw, label=m, color=colors[idx % len(colors)], alpha=0.9)
        ax.set_xticks(x, avail_main, rotation=25, ha="right")
        ax.set_ylim(0, 108)
        ax.set_ylabel("ASV Reject Rate @ Calibrated 0.3706 (% ↑)")
        ax.set_title("L2 Scissors Gap: Voice Privacy Survival Across Lossy Codecs & Spectral Gating Denoiser")
        ax.grid(axis="y", ls=":", alpha=0.5)
        ax.legend(fontsize=8, ncol=min(4, len(methods)))
        p1 = os.path.join(out_dir, "l2_scissors_curve.png")
        fig.savefig(p1, dpi=160)
        plt.close(fig)
        saved.append(p1)

    # Figure B1-B: Opus bitrate ladder curve
    if len(avail_opus) >= 2:
        fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
        x = np.arange(len(avail_opus))
        xlabels = ["Clean (∞)" if c == "none" else c.replace("opus_", "") + " kbps" for c in avail_opus]
        for idx, m in enumerate(methods):
            ys = [
                results["methods"][m].get(c, {}).get("asv_reject_cal", 0.0) * 100.0
                for c in avail_opus
            ]
            ax.plot(x, ys, marker="o", lw=2.0, label=m, color=colors[idx % len(colors)])
        ax.set_xticks(x, xlabels)
        ax.set_ylim(0, 108)
        ax.set_xlabel("Opus Bitrate Ladder")
        ax.set_ylabel("ASV Reject Rate @ Calibrated 0.3706 (% ↑)")
        ax.set_title("L2 Opus Bitrate Degradation Curve (∞ -> 64 -> 32 -> 24 -> 16 -> 8 kbps)")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8)
        p2 = os.path.join(out_dir, "l2_opus_bitrate_curve.png")
        fig.savefig(p2, dpi=160)
        plt.close(fig)
        saved.append(p2)

    return saved


def _match_pairs_from_metrics(metrics_json: str, audio_dir: str, limit: int) -> list[tuple[str, str, str]]:
    """从 run 的 metrics.json（如 a001 gpu2_libri_s0）精准配对原音与受保护音频。"""
    d = json.loads(Path(metrics_json).read_text(encoding="utf-8"))
    samples = d.get("samples", [])
    pdir = Path(audio_dir if os.path.isabs(audio_dir) else os.path.join(ROOT, audio_dir))
    pairs: list[tuple[str, str, str]] = []
    for i, s in enumerate(samples):
        c_rel = s.get("path", "")
        c_path = c_rel if os.path.isabs(c_rel) else os.path.join(ROOT, c_rel)
        if not os.path.exists(c_path):
            continue
        stem = Path(c_rel).stem
        sid = s.get("id", i)
        cands = [
            pdir / f"{sid:03d}_protected.wav",
            pdir / f"{sid:02d}_protected.wav",
            pdir / f"{i:03d}_protected.wav",
            pdir / f"{i:02d}_protected.wav",
            pdir / f"{stem}_protected.wav",
            pdir / f"{stem}.wav",
        ]
        p_path = next((str(q) for q in cands if q.exists()), None)
        if p_path:
            pairs.append((stem, c_path, p_path))
            if limit > 0 and len(pairs) >= limit:
                break
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="librispeech_spk4446_aligned100")
    ap.add_argument("--a001-dir", default="", help="a001 受保护音频目录")
    ap.add_argument("--a001-metrics", default="", help="可选：a001 的 metrics.json（用于精准匹配非同一 manifest 的原音）")
    ap.add_argument("--a009-baseline-dir", default="", help="a009 原版(M0)受保护音频目录")
    ap.add_argument("--a009-variants-glob", default="", help="a009 Enkidu-Plus 变体目录通配符")
    ap.add_argument("--a090-orig-dir", default="", help="a090 原音 Kaldi 目录（含 wav.scp）")
    ap.add_argument("--a090-dir", default="", help="a090 匿名音目录（Kaldi 目录或普通 wav 目录）")
    ap.add_argument("--method", action="append", default=[], help="自定义方法名与目录，如 name=path/to/audio")
    ap.add_argument("--attacks", default=DEFAULT_ATTACKS)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-whisper", action="store_true", help="跳过 Whisper WER 计算以提速")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--out", default="results/bonus/l2_cross_channel_matrix.json")
    args = ap.parse_args()

    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    rows, m_sha = _resolve_manifest_rows(args.manifest, args.limit)

    method_pairs: dict[str, list[tuple[str, str, str]]] = {}
    if args.a001_dir:
        if args.a001_metrics and os.path.exists(args.a001_metrics):
            method_pairs["a001_vguard"] = _match_pairs_from_metrics(args.a001_metrics, args.a001_dir, args.limit)
        else:
            method_pairs["a001_vguard"] = _match_pairs_from_dir(rows, args.a001_dir)
    if args.a009_baseline_dir:
        method_pairs["a009_M0_paper"] = _match_pairs_from_dir(rows, args.a009_baseline_dir)
    if args.a009_variants_glob:
        for d in sorted(glob.glob(args.a009_variants_glob)):
            tag = Path(d).parent.name.split("bonus_")[-1] if "bonus_" in d else Path(d).parent.name
            method_pairs[f"a009_{tag}"] = _match_pairs_from_dir(rows, d)
    if args.a090_dir:
        if args.a090_orig_dir and os.path.exists(os.path.join(args.a090_dir, "wav.scp")):
            method_pairs["a090_ganmulti"] = _match_a090_kaldi(args.a090_orig_dir, args.a090_dir, args.limit)
        else:
            method_pairs["a090_ganmulti"] = _match_pairs_from_dir(rows, args.a090_dir)
    for spec in args.method:
        if "=" not in spec:
            continue
        name, d = spec.split("=", 1)
        method_pairs[name.strip()] = _match_pairs_from_dir(rows, d.strip())

    method_pairs = {k: v for k, v in method_pairs.items() if v}
    if not method_pairs:
        raise RuntimeError("未匹配到任何方法的受保护音频，请检查目录参数")

    embedder = SpeakerEmbedder.get(device=args.device, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
    whisper_model = None
    if not args.skip_whisper:
        import whisper

        shipped = os.path.join(ROOT, "checkpoints", "whisper")
        root = shipped if os.path.exists(os.path.join(shipped, f"{args.whisper_model}.pt")) else os.path.join(ROOT, ".cache", "whisper")
        whisper_model = whisper.load_model(args.whisper_model, device=args.device, download_root=root)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "manifest": args.manifest,
        "manifest_sha256": m_sha,
        "thresholds": {"calibrated_ecapa": CAL_ECAPA_THRESH, "paper_ecapa": PAPER_ECAPA_THRESH},
        "attacks": attacks,
        "methods": {},
    }

    t0 = time.time()
    for m_name, pairs in method_pairs.items():
        print(f"=== [BX-2] method={m_name} (n={len(pairs)}) ===", flush=True)
        # 预加载原音 embedding 与转写
        clean_cache: dict[str, tuple[np.ndarray, str]] = {}
        for uid, c_path, _p_path in pairs:
            c_aud = load_audio(c_path, sr=16000)
            c_emb = embedder.embed(c_aud.wav, 16000)
            c_txt = ""
            if whisper_model is not None:
                c_txt = whisper_model.transcribe(c_aud.wav.astype(np.float32), language="en")["text"].strip()
            clean_cache[uid] = (c_emb, c_txt)

        payload["methods"][m_name] = {}
        for kind in attacks:
            secs_list, wers_list = [], []
            for idx, (uid, _c_path, p_path) in enumerate(pairs):
                p_aud = load_audio(p_path, sr=16000)
                if kind == "none":
                    a_aud = p_aud
                else:
                    a_aud = atk.apply_attack(p_aud, kind, seed=stable_seed("bonus_l2", m_name, kind, idx))
                if a_aud.sr != 16000:
                    from src.core.io import resample

                    a_aud = resample(a_aud, 16000)
                c_emb, c_txt = clean_cache[uid]
                a_emb = embedder.embed(a_aud.wav, 16000)
                secs_list.append(_cos(c_emb, a_emb))
                if whisper_model is not None and c_txt:
                    a_txt = whisper_model.transcribe(a_aud.wav.astype(np.float32), language="en")["text"].strip()
                    wers_list.append(wer(c_txt, a_txt))

            cell = {
                "n": len(secs_list),
                "secs_after": round(mean(secs_list), 4),
                "secs_std": round(float(np.std(secs_list)), 4),
                "asv_reject_cal": round(mean([1.0 if s < CAL_ECAPA_THRESH else 0.0 for s in secs_list]), 4),
                "asv_reject_paper": round(mean([1.0 if s < PAPER_ECAPA_THRESH else 0.0 for s in secs_list]), 4),
                "whisper_wer": round(mean(wers_list), 4) if wers_list else None,
            }
            payload["methods"][m_name][kind] = cell
            print(
                f"  [{m_name} | {kind:12s}] SECS={cell['secs_after']:.4f} "
                f"Reject@0.37={cell['asv_reject_cal']*100:5.1f}% "
                f"Reject@0.29={cell['asv_reject_paper']*100:5.1f}% "
                f"WER={cell['whisper_wer']}",
                flush=True,
            )
            # 每跑完一个 cell 即落盘断点
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    payload["elapsed_s"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    figs = plot_bonus_l2_figures(payload, str(out_path.parent))
    print(f"-> {out_path} | figures: {figs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
