"""从 run 的 stdout.log 恢复逐样本指标（崩溃/被 kill 时 metrics.json 没写出来）。

背景：`tools/evaluate.py` 早期只在 run 末尾写 metrics.json，一个 20 条的 run 崩在第 19 条
会把前 18 条全丢掉（2026-12-11 真实发生）。现在 evaluate.py 已改成每样本落盘，这个脚本
用来抢救旧 run，并把多个 run 的 samples 合并成一份 metrics.json。

用法：
    python tools/recover_run.py --run results/runs/<dir> --manifest libritts_4to8s_n20
    python tools/recover_run.py --run <dir1> --run <dir2> --out results/runs/<merged>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402,F401  （必须最先 import：它把 HF_HOME 指到工作区）
from src.core.io import load_audio, read_manifest, resample  # noqa: E402
from src.core.metrics import SpeakerEmbedder, mean  # noqa: E402
from src.core.runner import git_sha  # noqa: E402

LINE = re.compile(
    r"^\[(\d+)/\d+\] (\S+) SNR=(\S+) PESQ=(\S+) STOI=(\S+) WER\(asr\)=(\S+) t=([\d.]+)s"
)


def _f(v: str):
    try:
        return None if v in ("None", "nan", "") else float(v)
    except ValueError:
        return None


def parse_run(run_dir: str) -> dict[int, dict]:
    log = os.path.join(run_dir, "stdout.log")
    out: dict[int, dict] = {}
    if not os.path.exists(log):
        return out
    for line in open(log, encoding="utf-8", errors="ignore"):
        m = LINE.match(line.strip())
        if not m:
            continue
        i = int(m.group(1)) - 1
        out[i] = {
            "id": i,
            "path": m.group(2),
            "snr_db": _f(m.group(3)),
            "pesq": _f(m.group(4)),
            "stoi": _f(m.group(5)),
            "asr_wer": _f(m.group(6)),
            "elapsed_s": _f(m.group(7)),
        }
    # 已写出 metrics.json 的样本优先（字段更全）
    mpath = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mpath):
        for s in json.load(open(mpath, encoding="utf-8")).get("samples", []) or []:
            out[int(s["id"])] = s
    return out


def add_sim(samples: dict[int, dict], run_dir: str) -> None:
    emb = SpeakerEmbedder.get(device="cpu", savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
    for s in samples.values():
        w = os.path.join(run_dir, "audio", f"{int(s['id']):02d}_protected.wav")
        if not os.path.exists(w) or s.get("sim_orig_vs_protected") is not None:
            continue
        clean = load_audio(os.path.join(ROOT, s["path"]), sr=16000)
        adv = load_audio(w, sr=16000)
        n = min(len(clean.wav), len(adv.wav))
        s["sim_orig_vs_protected"] = round(
            emb.similarity(clean.wav[:n], adv.wav[:n], sr=16000), 4
        )
        s["dur"] = round(clean.duration, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    merged: dict[int, dict] = {}
    for r in args.run:
        d = r if os.path.isabs(r) else os.path.join(ROOT, r)
        part = parse_run(d)
        add_sim(part, d)
        merged.update(part)
        print(f"{os.path.relpath(d, ROOT)}: {len(part)} samples")

    if not merged:
        print("没有可恢复的样本")
        return 1
    samples = [merged[k] for k in sorted(merged)]

    def avg(key: str):
        vals = [s.get(key) for s in samples]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return round(float(np.mean(vals)), 4) if vals else None

    metrics = {
        "snr_db": avg("snr_db"),
        "stoi": avg("stoi"),
        "pesq": avg("pesq"),
        "asr_wer": avg("asr_wer"),
        "sim_orig_vs_protected": avg("sim_orig_vs_protected"),
        "dur_mean": avg("dur"),
        "n_samples": len(samples),
    }
    ts = time.strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = args.out or os.path.join(
        ROOT, "results", "runs", f"{ts}_{git_sha(ROOT)}_a001_paper_table_recovered"
    )
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "slug": "a001",
        "exp": "paper_table",
        "created_at": ts,
        "manifest": args.manifest or os.path.basename(samples[0]["path"]),
        "manifest_sha256": "",
        "n": len(samples),
        "seed_policy": "stable_v1",
        "note": "由 tools/recover_run.py 从 stdout.log 恢复 + 重算 SIM；PESQ 本机不可用",
        "metrics": metrics,
        "samples": samples,
    }
    if args.manifest:
        mp = os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl")
        if os.path.exists(mp):
            payload["manifest_sha256"] = __import__("hashlib").sha256(
                open(mp, "rb").read()
            ).hexdigest()
            payload["manifest"] = args.manifest
    json.dump(payload, open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("->", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
