"""a090 评测：按 VPC 的 trials 计算 **EER**（隐私）+ 按参考文本算 **MER**（效用）。

数据格式（匿名化 pipeline 的 formatted_data）：
    <data>/<dataset>_enrolls/{wav.scp,utt2spk,spk2utt}
    <data>/<dataset>_trials_f|m/{wav.scp,utt2spk,trials}
    <data>/<dataset>_enrolls_anon/...  (suffix 可配)

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_eval_eer.py --mode asv
    /opt/e2e-a090-venv/bin/python tools/a090_eval_eer.py --mode asr
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = "/opt/e2e-repro"
sys.path.insert(0, ROOT)
ASV_DIR = "/opt/e2e/checkpoints/a090/asv_orig/exp/asv_orig"
WHISPER_PT = os.path.join(ROOT, "checkpoints/whisper/large-v3.pt")


def read_kaldi(path: Path) -> dict:
    d = {}
    if not path.exists():
        return d
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split(" ", 1)
        if len(p) == 2:
            d[p[0]] = p[1]
    return d


def cosine(a, b):
    import numpy as np

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def compute_eer(scores, labels):
    """labels: 1=target, 0=non-target。返回 EER(%)，即 FPR == FNR (= 1 - TPR) 处。"""
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    P = int(np.sum(labels == 1))
    N = int(np.sum(labels == 0))
    if P == 0 or N == 0:
        return float("nan")

    # 按分数从高到低扫阈值；相同分数作为一个批次处理，避免顺序依赖
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]

    # 起点：阈值 > max(score)，全部判为拒绝 -> FPR=0, FNR=1
    fprs = [0.0]
    fnrs = [1.0]
    tp = 0
    fp = 0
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
        i = j

    fprs_arr = np.asarray(fprs, dtype=np.float64)
    fnrs_arr = np.asarray(fnrs, dtype=np.float64)
    diff = fprs_arr - fnrs_arr
    # 找到首次 diff >= 0 的点，与前一点线性插值求精确交点
    idx = int(np.searchsorted(diff, 0.0, side="left"))
    if idx == 0:
        return float(fprs_arr[0] * 100.0)
    if idx >= len(diff):
        return float(fnrs_arr[-1] * 100.0)
    if diff[idx] == 0.0:
        return float(fprs_arr[idx] * 100.0)
    # 线性插值：在 [idx-1, idx] 间 fpr 与 fnr 交叉
    d0, d1 = diff[idx - 1], diff[idx]
    t = -d0 / (d1 - d0) if (d1 - d0) != 0 else 0.5
    eer = fprs_arr[idx - 1] + t * (fprs_arr[idx] - fprs_arr[idx - 1])
    return float(eer * 100.0)


def parse_trial_label(tok: str) -> int:
    """兼容 VPC 标准 `target`/`nontarget` 与旧版 `1`/`0`。"""
    low = tok.strip().lower()
    if low in ("target", "1", "true", "yes"):
        return 1
    if low in ("nontarget", "non-target", "0", "false", "no"):
        return 0
    raise ValueError(f"无法识别的 trial 标签: {tok!r}")


def load_asv():
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(source=ASV_DIR, savedir=ASV_DIR, run_opts={"device": "cpu"})


def embed(model, path):
    import torch

    from src.core.io import load_audio

    a = load_audio(str(path), sr=16000)
    with torch.no_grad():
        e = model.encode_batch(torch.from_numpy(a.wav).float().unsqueeze(0))
    return e.squeeze().cpu().numpy()


def main() -> int:
    import json
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/e2e/third_party/results/vpc/formatted_data/ims_sttts")
    ap.add_argument("--dataset", default="libri_dev")
    ap.add_argument("--suffix", default="anon", choices=["anon", "orig"])
    ap.add_argument("--mode", default="asv", choices=["asv", "asr"])
    ap.add_argument("--trials", default="", help="逗号分隔，默认自动探测 trials_f/trials_m/trials_*_common")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="可选 JSON 输出路径")
    args = ap.parse_args()

    data = Path(args.data_dir)
    suf = "_anon" if args.suffix == "anon" else ""
    if args.trials:
        trial_names = [t.strip() for t in args.trials.split(",") if t.strip()]
    elif args.dataset.startswith("vctk"):
        trial_names = ["trials_f_common", "trials_f", "trials_m_common", "trials_m"]
    else:
        trial_names = ["trials_f", "trials_m"]

    summary = {"dataset": args.dataset, "suffix": args.suffix, "mode": args.mode, "results": {}}

    if args.mode == "asv":
        asv = load_asv()
        emb_cache: dict[str, np.ndarray] = {}

        def get_emb(wav_path: str) -> np.ndarray:
            if wav_path not in emb_cache:
                emb_cache[wav_path] = embed(asv, wav_path)
            return emb_cache[wav_path]

        enr_dir = data / f"{args.dataset}_enrolls{suf}"
        enr_utt2spk = read_kaldi(enr_dir / "utt2spk")
        enr_wav = read_kaldi(enr_dir / "wav.scp")
        # VPC 标准：每个说话人的 enroll embedding 是该说话人所有 enroll 音频 embedding 的均值
        spk2utts: dict[str, list[str]] = {}
        for u, s in enr_utt2spk.items():
            if u in enr_wav:
                spk2utts.setdefault(s, []).append(u)
        spk2emb: dict[str, np.ndarray] = {}
        for s, utts in spk2utts.items():
            vecs = []
            for u in utts:
                try:
                    vecs.append(get_emb(enr_wav[u]))
                except Exception as e:  # noqa: BLE001
                    print(f"  [warn] enroll {u}: {type(e).__name__}: {e}")
            if vecs:
                spk2emb[s] = np.mean(np.stack(vecs, axis=0), axis=0)

        for trials_name in trial_names:
            tr_dir = data / f"{args.dataset}_{trials_name}{suf}"
            ref_tr_dir = data / f"{args.dataset}_{trials_name}"
            if not tr_dir.exists():
                print(f"[skip] {tr_dir} 不存在")
                continue
            tr_wav = read_kaldi(tr_dir / "wav.scp")
            trials_file = tr_dir / "trials" if (tr_dir / "trials").exists() else ref_tr_dir / "trials"
            if not trials_file.exists():
                print(f"[skip] 缺 trials 文件: {trials_file}")
                continue
            trials = []
            for line in trials_file.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) >= 3:
                    trials.append((p[0], p[1], parse_trial_label(p[2])))
            if args.limit:
                trials = trials[: args.limit]
            scores, labels = [], []
            skipped = 0
            for spk, utt, lab in trials:
                if spk not in spk2emb or utt not in tr_wav:
                    skipped += 1
                    continue
                try:
                    s = cosine(spk2emb[spk], get_emb(tr_wav[utt]))
                except Exception as e:  # noqa: BLE001
                    skipped += 1
                    print(f"  [warn] {utt}: {type(e).__name__}: {e}")
                    continue
                scores.append(s)
                labels.append(lab)
            if scores:
                eer = compute_eer(scores, labels)
                n_pos = sum(labels)
                n_neg = len(labels) - n_pos
                summary["results"][trials_name] = {
                    "n": len(scores), "n_target": n_pos, "n_nontarget": n_neg,
                    "skipped": skipped, "eer_pct": round(eer, 3) if np.isfinite(eer) else None,
                }
                print(f"{args.dataset}/{trials_name}{suf}: n={len(scores)} (pos={n_pos}/neg={n_neg}) "
                      f"skipped={skipped} EER={eer:.2f}%")
            else:
                print(f"{args.dataset}/{trials_name}{suf}: 没有可用 trials（skipped={skipped}）")

    else:
        import whisper

        from src.core.metrics import wer as wer_fn

        w = whisper.load_model(WHISPER_PT, device="cpu")
        for trials_name in trial_names:
            tr_dir = data / f"{args.dataset}_{trials_name}{suf}"
            ref_dir = data / f"{args.dataset}_{trials_name}"
            if not tr_dir.exists():
                continue
            texts = read_kaldi(ref_dir / "text")
            wav = read_kaldi(tr_dir / "wav.scp")
            vals = []
            for utt, path in list(wav.items())[: args.limit or None]:
                hyp = w.transcribe(str(path), language="en")["text"]
                vals.append(wer_fn(texts.get(utt, ""), hyp))
            if vals:
                mean_wer = sum(vals) / len(vals)
                summary["results"][trials_name] = {"n": len(vals), "wer": round(mean_wer, 4)}
                print(f"{args.dataset}/{trials_name}{suf}: n={len(vals)} MER/WER={mean_wer:.4f}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("->", out_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
