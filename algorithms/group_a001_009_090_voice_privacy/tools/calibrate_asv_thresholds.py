"""标定 a009 的 5 个 ASV（重点解决 X-Vector 论文阈值 0.9379 在 SpeechBrain 版退化恒 1.0 的问题）。

原理：
  在服务器已有的 LibriSpeech（默认 train-clean-100，251 说话人）上，确定性采样
  N 对同说话人（target）与 N 对异说话人（nontarget）语音对，计算各 ASV 的余弦相似度分布、
  精确 EER 与 EER 点阈值，并与论文 Table 3 阈值并列输出到 `results/asv_thresholds_calibrated.json`。

  该 JSON 可直接传给：
    tools/evaluate_a009.py --thresholds results/asv_thresholds_calibrated.json
    tools/spr_dpr.py       --thresholds results/asv_thresholds_calibrated.json

用法：
    HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/calibrate_asv_thresholds.py \\
        --asv ecapa,xvector,resnet,campplus,eres2net --pairs 200 \\
        --out results/asv_thresholds_calibrated.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.asv import MODELSCOPE, THRESHOLDS, get as get_asv  # noqa: E402
from src.core.io import load_audio  # noqa: E402


def compute_eer_and_threshold(pos_scores: list[float] | np.ndarray,
                              neg_scores: list[float] | np.ndarray) -> tuple[float, float]:
    """返回 (eer_pct, threshold)，其中 score >= threshold 判为同说话人。"""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan"), float("nan")

    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(pos.size, dtype=np.int32), np.zeros(neg.size, dtype=np.int32)])
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]

    P, N = float(pos.size), float(neg.size)
    fprs, fnrs, ths = [0.0], [1.0], [float(s_sorted[0]) + 1e-6]
    tp = fp = 0
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        batch = l_sorted[i:j]
        tp += int(np.sum(batch == 1))
        fp += int(np.sum(batch == 0))
        fprs.append(fp / N)
        fnrs.append(1.0 - tp / P)
        ths.append(float(s_sorted[i]))
        i = j

    fprs_a = np.asarray(fprs, dtype=np.float64)
    fnrs_a = np.asarray(fnrs, dtype=np.float64)
    ths_a = np.asarray(ths, dtype=np.float64)
    diff = fprs_a - fnrs_a
    idx = int(np.searchsorted(diff, 0.0, side="left"))
    if idx == 0:
        return float(fprs_a[0] * 100.0), float(ths_a[0])
    if idx >= len(diff):
        return float(fnrs_a[-1] * 100.0), float(ths_a[-1])
    if diff[idx] == 0.0:
        return float(fprs_a[idx] * 100.0), float(ths_a[idx])
    d0, d1 = diff[idx - 1], diff[idx]
    t = -d0 / (d1 - d0) if (d1 - d0) != 0 else 0.5
    eer = fprs_a[idx - 1] + t * (fprs_a[idx] - fprs_a[idx - 1])
    th = ths_a[idx - 1] + t * (ths_a[idx] - ths_a[idx - 1])
    return float(eer * 100.0), float(th)


def sample_verification_pairs(data_dir: Path, n_pairs: int, seed: int,
                              exclude_spks: set[str] | None = None,
                              n_spks: int = 30, utts_per_spk: int = 4,
                              min_dur: float = 1.5, max_dur: float = 6.0
                              ) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """用紧凑说话人池采样正/负验证对（如 30 人 × 4 条 1.5–6s 短音频 = 120 条唯一音频，可产 180 正 + 180 负对）。

    相比从全库 251 人随机抽 400 对（~786 条 13s 长音频），唯一音频数减少 6.5 倍、总时长减少 15 倍，
    在 CPU 上将 ResNet/Cam++/ERes2Net 标定耗时从 >1.5 小时压到 ~2 分钟，且时长分布更贴合 a009 论文（4.94s）。
    """
    import soundfile as sf

    rng = random.Random(seed)
    exclude = exclude_spks or set()
    by_spk: dict[str, list[Path]] = defaultdict(list)
    for ext in ("*.flac", "*.wav"):
        for p in sorted(data_dir.rglob(ext)):
            spk = p.stem.split("-")[0].split("_")[0]
            if spk in exclude:
                continue
            by_spk[spk].append(p)

    all_spks = sorted(s for s, files in by_spk.items() if len(files) >= 2)
    if len(all_spks) < 2:
        raise RuntimeError(f"{data_dir} 至少需要 2 个说话人（每人 >=2 条音频），当前={len(all_spks)}")

    rng.shuffle(all_spks)
    pool: dict[str, list[Path]] = {}
    for s in all_spks:
        if len(pool) >= n_spks:
            break
        files = list(by_spk[s])
        rng.shuffle(files)
        short = []
        fallback = []
        for f in files:
            try:
                dur = float(sf.info(str(f)).duration)
            except Exception:  # noqa: BLE001
                continue
            if min_dur <= dur <= max_dur:
                short.append(f)
                if len(short) >= utts_per_spk:
                    break
            elif dur >= 0.5 and len(fallback) < utts_per_spk:
                fallback.append(f)
        chosen = short if len(short) >= 2 else fallback
        if len(chosen) >= 2:
            pool[s] = chosen[:utts_per_spk]

    spks = sorted(pool)
    if len(spks) < 2:
        raise RuntimeError(f"过滤时长后可用说话人不足 2 人（{data_dir}）")

    # 池内所有同说话人组合（30 人 × C(4,2)=6 => 180 正对）
    all_pos: list[tuple[Path, Path]] = []
    for s in spks:
        fs = pool[s]
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                all_pos.append((fs[i], fs[j]))
    rng.shuffle(all_pos)
    pos_pairs = all_pos[:n_pairs] if n_pairs > 0 else all_pos
    target_n = len(pos_pairs)

    neg_pairs: list[tuple[Path, Path]] = []
    seen_neg: set[tuple[Path, Path]] = set()
    attempts = 0
    while len(neg_pairs) < target_n and attempts < target_n * 30:
        attempts += 1
        s1, s2 = rng.sample(spks, 2)
        a, b = rng.choice(pool[s1]), rng.choice(pool[s2])
        key = (min(a, b), max(a, b))
        if key not in seen_neg:
            seen_neg.add(key)
            neg_pairs.append((a, b))

    return pos_pairs, neg_pairs


def _extract_modelscope_embs(model, paths: list[Path]) -> dict[Path, np.ndarray] | None:
    """尝试用 ModelScope 3D-Speaker 的 output_emb=True 单次提取每条音频的 embedding，避免 O(pairs) 重复推理。"""
    if not paths:
        return {}
    try:
        probe = model([str(paths[0]), str(paths[0])], output_emb=True)
        if not (isinstance(probe, dict) and "embs" in probe and len(probe["embs"]) >= 1):
            return None
    except Exception:  # noqa: BLE001
        return None

    embs: dict[Path, np.ndarray] = {}
    # 每次成对喂两条不同音频，单次 pipeline 调用拿两条 embedding，推理量再减半！
    for i in range(0, len(paths), 2):
        pa = paths[i]
        pb = paths[i + 1] if i + 1 < len(paths) else paths[i]
        out = model([str(pa), str(pb)], output_emb=True)
        e = out["embs"]
        embs[pa] = np.asarray(e[0], dtype=np.float32).reshape(-1)
        if pb != pa:
            embs[pb] = np.asarray(e[1], dtype=np.float32).reshape(-1)
    return embs


def main() -> int:
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "src", "LibriSpeech", "train-clean-100"))
    ap.add_argument("--asv", default="ecapa,xvector,resnet,campplus,eres2net")
    ap.add_argument("--pairs", type=int, default=180, help="正/负样本各采样对数上限（默认 180 = 共 360 对）")
    ap.add_argument("--spks", type=int, default=30, help="紧凑说话人池人数")
    ap.add_argument("--utts-per-spk", type=int, default=4, help="每人抽取短音频条数")
    ap.add_argument("--max-dur", type=float, default=6.0, help="优先抽取 <=max_dur 秒音频（贴合 a009 4.94s）")
    ap.add_argument("--exclude-spks", default="4446", help="排除测试说话人防数据泄漏")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=20251214)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "asv_thresholds_calibrated.json"))
    args = ap.parse_args()

    excl = {s.strip() for s in args.exclude_spks.split(",") if s.strip()}
    pos_pairs, neg_pairs = sample_verification_pairs(
        Path(args.data_dir), args.pairs, args.seed,
        exclude_spks=excl, n_spks=args.spks, utts_per_spk=args.utts_per_spk, max_dur=args.max_dur,
    )
    unique_paths = sorted({p for pair in pos_pairs + neg_pairs for p in pair})
    print(f"sampled pos={len(pos_pairs)} neg={len(neg_pairs)} unique_utts={len(unique_paths)} "
          f"from {args.data_dir} (excluded={sorted(excl)})", flush=True)

    wav_cache = {p: load_audio(str(p), sr=16000).wav for p in unique_paths}
    dur_mean = float(np.mean([len(w) / 16000.0 for w in wav_cache.values()]))
    print(f"loaded {len(wav_cache)} unique utterances (mean dur={dur_mean:.2f}s)", flush=True)

    asv_names = [a.strip() for a in args.asv.split(",") if a.strip()]
    details: dict[str, dict] = {}
    thresholds_out: dict[str, float] = {}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def _save():
        payload = {
            "data_dir": args.data_dir,
            "seed": args.seed,
            "n_pos": len(pos_pairs),
            "n_neg": len(neg_pairs),
            "unique_utts": len(unique_paths),
            "mean_dur_s": round(dur_mean, 2),
            "excluded_spks": sorted(excl),
            "thresholds": thresholds_out,
            "details": details,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    for name in asv_names:
        t0 = time.time()
        m = get_asv(name, args.device)
        pos_s, neg_s = [], []
        if name not in MODELSCOPE:
            emb_cache = {}
            for idx, (p, wav) in enumerate(wav_cache.items(), 1):
                emb_cache[p] = m.embed(wav)
                if idx % 40 == 0 or idx == len(wav_cache):
                    print(f"  [{name}] embedded {idx}/{len(wav_cache)} ({time.time()-t0:.1f}s)", flush=True)

            def _sim(pa: Path, pb: Path) -> float:
                a, b = emb_cache[pa], emb_cache[pb]
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        else:
            ms_embs = _extract_modelscope_embs(m.model, unique_paths)
            if ms_embs is not None:
                print(f"  [{name}] extracted {len(ms_embs)} embs via output_emb ({time.time()-t0:.1f}s)", flush=True)

                def _sim(pa: Path, pb: Path) -> float:
                    a, b = ms_embs[pa], ms_embs[pb]
                    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            else:
                def _sim(pa: Path, pb: Path) -> float:
                    out = m.model([str(pa), str(pb)])
                    return float(out["score"] if isinstance(out, dict) else out)

        for pa, pb in pos_pairs:
            pos_s.append(_sim(pa, pb))
        for pa, pb in neg_pairs:
            neg_s.append(_sim(pa, pb))

        eer_pct, th = compute_eer_and_threshold(pos_s, neg_s)
        thresholds_out[name] = round(th, 4)
        details[name] = {
            "paper_threshold": THRESHOLDS[name],
            "calibrated_threshold": round(th, 4),
            "eer_pct": round(eer_pct, 3),
            "pos_mean": round(float(np.mean(pos_s)), 4),
            "pos_std": round(float(np.std(pos_s)), 4),
            "neg_mean": round(float(np.mean(neg_s)), 4),
            "neg_std": round(float(np.std(neg_s)), 4),
            "n_pos": len(pos_s),
            "n_neg": len(neg_s),
            "elapsed_s": round(time.time() - t0, 1),
        }
        d = details[name]
        print(f"{name:10s} paper_th={d['paper_threshold']:.4f} -> cal_th={d['calibrated_threshold']:.4f} "
              f"EER={d['eer_pct']:.2f}% (pos={d['pos_mean']:.3f}±{d['pos_std']:.3f}, "
              f"neg={d['neg_mean']:.3f}±{d['neg_std']:.3f}, {d['elapsed_s']}s)", flush=True)
        _save()

    print("->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
