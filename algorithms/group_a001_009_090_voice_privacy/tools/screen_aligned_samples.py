"""论文式样本筛选：只保留"6 个 TTS 都能与原音完美对齐"的样本（a009 §5.1）。

两段式（TTS 与 ASR/ASV 在不同 venv）：
    1) /opt/e2e-tts-venv/bin/python tools/gen_clones_for_screen.py --outdir results/screen_clones
    2) /opt/e2e-venv/bin/python   tools/screen_aligned_samples.py --clones results/screen_clones

每个候选样本、每个 TTS 算三项对齐指标：
    时长比 dur(clone)/dur(orig) ∈ [0.70, 1.40]
    Whisper WER ≤ 0.35
    ECAPA 相似度（clone vs orig） ≥ 0.45
三者全过 = 该 TTS 对齐；**6 个 TTS 全过** = 样本合格。
按 (通过 TTS 数, 平均相似度) 排序取前 N 条，生成 70/30 的 *_aligned manifest。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TTS_KEYS = ["speedy_speech", "fast_pitch", "glow_tts", "tacotron2_ddc", "tacotron2_dca", "your_tts"]


def transcript_for(wav_path: str) -> str:
    chap = os.path.dirname(wav_path)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0] == base:
                return parts[1]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="librispeech_spk4446_n100")
    ap.add_argument("--clones", default="results/screen_clones")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--name", default="librispeech_spk4446_aligned100")
    ap.add_argument("--wer-max", type=float, default=0.35)
    ap.add_argument("--dur-lo", type=float, default=0.70)
    ap.add_argument("--dur-hi", type=float, default=1.40)
    ap.add_argument("--sim-min", type=float, default=0.45)
    ap.add_argument("--outdir", default="results/screen")
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import whisper

    from src.core.asv import get as get_asv
    from src.core.io import load_audio, sha256_file, write_manifest
    from src.core.metrics import wer as wer_fn

    wname = os.environ.get("E2E_WHISPER_A009", "medium")
    wmodel = whisper.load_model(wname, device="cpu",
                                download_root=os.path.join(ROOT, "checkpoints", "whisper"))
    ecapa = get_asv("ecapa", "cpu")

    rows = [json.loads(l) for l in open(os.path.join(
        ROOT, "data", "manifests", f"{args.manifest}.jsonl"), encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    os.makedirs(os.path.join(ROOT, args.outdir), exist_ok=True)

    def asr(wav: np.ndarray, sr: int) -> str:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.wav")
            sf.write(p, wav, sr)
            return wmodel.transcribe(p)["text"]

    report = []
    for i, r in enumerate(rows):
        src = os.path.join(ROOT, r["path"])
        x = load_audio(src, sr=16000)
        text = transcript_for(src)
        rec = {"path": r["path"], "per_tts": {}}
        for k in TTS_KEYS:
            cp = os.path.join(ROOT, args.clones, k, f"{i:03d}.wav")
            if not os.path.exists(cp):
                rec["per_tts"][k] = {"error": "missing clone", "pass": False}
                continue
            cw, csr = sf.read(cp, dtype="float32")
            if csr != 16000:
                import librosa

                cw = librosa.resample(cw, orig_sr=csr, target_sr=16000)
            hyp = asr(cw, 16000).strip()
            dur_ratio = len(cw) / max(len(x.wav), 1)
            sim = ecapa.similarity(cw, x.wav)
            w = wer_fn(text, hyp)
            ok = (w <= args.wer_max and args.dur_lo <= dur_ratio <= args.dur_hi and sim >= args.sim_min)
            rec["per_tts"][k] = {"wer": round(w, 3), "dur_ratio": round(dur_ratio, 3),
                                 "sim": round(sim, 3), "pass": bool(ok)}
        rec["pass_count"] = sum(1 for v in rec["per_tts"].values() if v.get("pass"))
        sims = [v["sim"] for v in rec["per_tts"].values() if "sim" in v]
        rec["mean_sim"] = round(float(sum(sims) / len(sims)), 3) if sims else 0.0
        report.append(rec)
        print(f"[{i + 1}/{len(rows)}] pass={rec['pass_count']}/{len(TTS_KEYS)} "
              f"mean_sim={rec['mean_sim']} {os.path.basename(r['path'])}", flush=True)

    ranked = sorted(report, key=lambda z: (z["pass_count"], z["mean_sim"]), reverse=True)
    chosen = ranked[: args.n]
    n_train = int(round(len(chosen) * args.train_ratio))
    out_rows = []
    for j, rec in enumerate(chosen):
        p = os.path.join(ROOT, rec["path"])
        a = load_audio(p, sr=None)
        out_rows.append({
            "path": rec["path"], "sha256": sha256_file(p), "dur": round(a.duration, 3),
            "sr": a.sr, "spk": "4446", "split": "train" if j < n_train else "test",
            "align_pass": rec["pass_count"], "align_sim": rec["mean_sim"],
        })
    out = os.path.join(ROOT, "data", "manifests", f"{args.name}.jsonl")
    write_manifest(out, out_rows)
    json.dump(report, open(os.path.join(ROOT, args.outdir, f"{args.name}_screen.json"), "w",
                           encoding="utf-8"), indent=2, ensure_ascii=False)
    full = sum(1 for r in chosen if r["pass_count"] == len(TTS_KEYS))
    print(f"筛选完成：{len(rows)} 候选 → {len(chosen)} 入选（6/6 全通过 {full} 条）")
    print(f"-> {os.path.relpath(out, ROOT)}  train={n_train} test={len(out_rows) - n_train}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
