"""评测入口（唯一入口）。

用法：
  python tools/evaluate.py --exp paper_table --manifest libritts_subset --limit 3
  python tools/evaluate.py --exp ablation    --manifest libritts_subset --limit 2
  python tools/evaluate.py --exp matrix      --manifest libritts_subset --limit 3

每个 exp 都落 results/runs/<ts>_<sha>_a001_<exp>/：
  metrics.json / config.json / env.json / stdout.log / audio/*.wav
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import (  # noqa: E402
    load_audio,
    manifest_sha256,
    read_manifest,
    resample,
    save_audio,
)
from src.core.metrics import (  # noqa: E402
    SpeakerEmbedder,
    mean,
    pesq_score,
    snr_db,
    stoi_score,
    wer,
    wer_percent,
)
from src.core.runner import Run, env_fingerprint, tee_stdout  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402


def _load_manifest(name_or_path: str) -> tuple[list[dict], str]:
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(ROOT, "data", "manifests", f"{name_or_path}.jsonl")
    return read_manifest(path), path


def _verify_manifest(rows: list[dict]) -> list[str]:
    """核对 manifest 里的 sha256 与实际文件（§5.2：manifest 是评测集的唯一事实源）。

    只记录不通过的条目；文件缺失或 hash 不符都算失败，评测直接退出。
    """
    from src.core.io import sha256_file

    bad = []
    for r in rows:
        p = os.path.join(ROOT, r["path"]) if not os.path.isabs(r["path"]) else r["path"]
        if not os.path.exists(p):
            bad.append(f"{r['path']}: missing")
        elif sha256_file(p) != r["sha256"]:
            bad.append(f"{r['path']}: sha256 mismatch")
    return bad


def _prepare(path: str):
    """统一到 24 kHz 单声道（protect.py 的口径：TARGET_SR=24000）。"""
    return load_audio(os.path.join(ROOT, path) if not os.path.isabs(path) else path, sr=CONFIG.out_sr)


def _signal_metrics(clean, other) -> dict:
    """SNR 在原生采样率；PESQ/STOI 统一 16 kHz（PESQ 只支持 8/16 k，见 D005）。"""
    c16, o16 = resample(clean, CONFIG.metric_sr), resample(other, CONFIG.metric_sr)
    return {
        "snr_db": snr_db(clean.wav, other.wav),
        "pesq": pesq_score(c16.wav, o16.wav, sr=CONFIG.metric_sr, mode=CONFIG.pesq_mode),
        "stoi": stoi_score(c16.wav, o16.wav, sr=CONFIG.metric_sr),
    }


def _clean(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    # inf 写进 JSON 会变成非法的 Infinity（严格解析器/前端 JSON.parse 直接失败）
    return None if not np.isfinite(f) else round(f, 4)


def exp_paper_table(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    emb = SpeakerEmbedder.get(device=adapter.device, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
    samples = []
    os.makedirs(os.path.join(run.dir, "audio"), exist_ok=True)
    for i, row in enumerate(rows):
        idx = i + args.skip  # 断点续跑时保持原始序号
        t0 = time.time()
        audio = _prepare(row["path"])
        adv, meta = adapter.protect_long(audio, tag=f"{row['sha256'][:8]}_{idx}")
        sig = _signal_metrics(audio, adv)

        asr_before = adapter.transcribe(audio, engine="target")
        asr_after = adapter.transcribe(adv, engine="target")
        wh_before = adapter.transcribe(audio, engine="whisper")
        wh_after = adapter.transcribe(adv, engine="whisper")

        target = meta.get("target_text") or ""
        c16, a16 = resample(audio, CONFIG.metric_sr), resample(adv, CONFIG.metric_sr)
        rec = {
            "id": idx,
            "path": row["path"],
            "dur": round(audio.duration, 3),
            **{k: _clean(v) for k, v in sig.items()},
            "target_text": target,
            "asr_before": asr_before.strip(),
            "asr_after": asr_after.strip(),
            "asr_wer": round(wer(asr_before, asr_after), 4),
            "asr_wer_pct": round(wer_percent(asr_before, asr_after), 3),
            "asr_wer_vs_target_after": round(wer(target, asr_after), 4),
            "whisper_before": wh_before.strip(),
            "whisper_after": wh_after.strip(),
            "whisper_wer": round(wer(wh_before, wh_after), 4),
            "sim_orig_vs_protected": round(emb.similarity(c16.wav, a16.wav, sr=CONFIG.metric_sr), 4),
            "elapsed_s": round(time.time() - t0, 1),
            "protect_elapsed_s": round(meta.get("elapsed_s", 0.0), 1),
        }
        samples.append(rec)
        print(f"[{idx + 1}/{len(rows) + args.skip}] {row['path']} SNR={rec['snr_db']} PESQ={rec['pesq']} "
              f"STOI={rec['stoi']} WER(asr)={rec['asr_wer']} t={rec['elapsed_s']}s")
        save_audio(os.path.join(run.dir, "audio", f"{idx:02d}_protected.wav"), adv)
        # 每样本落一次盘：以前只在 run 末尾写 metrics.json，崩在第 19 条会丢掉前 18 条
        run.metrics["samples"] = samples
        run.write()
        # 长音频的反传图会把 8 GB 显存推到 7.7 GB、随后掉速 4-8 倍；每个样本后回收
        if CONFIG.resolve_device() == "cuda":
            import torch

            torch.cuda.empty_cache()

    run.metrics["metrics"] = {
        "snr_db": _clean(mean([s["snr_db"] for s in samples])),
        "pesq": _clean(mean([s["pesq"] for s in samples])),
        "stoi": _clean(mean([s["stoi"] for s in samples])),
        "asr_wer": round(mean([s["asr_wer"] for s in samples]), 4),
        "asr_wer_pct": round(mean([s["asr_wer_pct"] for s in samples]), 3),
        "whisper_wer": round(mean([s["whisper_wer"] for s in samples]), 4),
        "sim_orig_vs_protected": round(mean([s["sim_orig_vs_protected"] for s in samples]), 4),
        "protect_elapsed_s_mean": round(mean([s["protect_elapsed_s"] for s in samples]), 1),
        "rtf": round(mean([s["protect_elapsed_s"] / max(s["dur"], 1e-6) for s in samples]), 2),
        "dur_mean": round(mean([s["dur"] for s in samples]), 2),
    }
    run.metrics["samples"] = samples


def exp_ablation(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    """Table 4 的不可感知性+防护双维度消融：{完整, w/o Lfea, w/o Lasr, w/o Lpsy&L2}。"""
    from src.plugins.a001.ablation import build_class, save_diff

    emb = SpeakerEmbedder.get(device=adapter.device, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
    variants = args.variants.split(",") if args.variants else ["full", "no_fea", "no_asr", "no_psy_l2"]
    out = {}
    for variant in variants:
        save_diff(run.dir, CONFIG.upstream, variant)
        cls = build_class(CONFIG.upstream, adapter.device, variant)
        # 上游构造函数里按相对路径读 tts_models/configs/*.json，必须在 upstream 目录下构造
        cwd = os.getcwd()
        try:
            os.chdir(CONFIG.upstream)
            adapter._defender = cls(asr_name=CONFIG.asr_name, epsilon=CONFIG.epsilon(),
                                    max_items=CONFIG.epochs, device=adapter.device)
        finally:
            os.chdir(cwd)
        sigs, texts, sims = [], [], []
        for i, row in enumerate(rows):
            audio = _prepare(row["path"])
            # 消融对照必须"只改损失项"：种子若带 variant 名，4 个变体的初始 δ 和
            # 随机目标文本都不同，差异会和消融效应混在一起（种子方差 ≈ ±3 dB）。
            adv, _meta = adapter.protect(audio, tag=f"abl_{i}")
            sigs.append(_signal_metrics(audio, adv))
            texts.append((adapter.transcribe(audio, engine="target"),
                          adapter.transcribe(adv, engine="target")))
            c16, a16 = resample(audio, CONFIG.metric_sr), resample(adv, CONFIG.metric_sr)
            sims.append(emb.similarity(c16.wav, a16.wav, sr=CONFIG.metric_sr))
        out[variant] = {
            "snr_db": _clean(mean([s["snr_db"] for s in sigs])),
            "pesq": _clean(mean([s["pesq"] for s in sigs])),
            "stoi": _clean(mean([s["stoi"] for s in sigs])),
            "asr_wer": round(mean([wer(a, b) for a, b in texts]), 4),
            "sim_orig_vs_protected": _clean(mean(sims)),
        }
        print(f"[ablation] {variant}: {out[variant]}", flush=True)
        run.metrics["metrics"] = out
        run.write()
    adapter._defender = None
    run.metrics["metrics"] = out


def exp_matrix(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    """信道矩阵：攻击后"保护是否还活着"。

    本组自定义口径（repro.md D013）：
      wer_vs_orig   = WER(ASR(原音), ASR(攻击后的受保护音频))  越大 = 保护越有效
      wer_vs_target = WER(目标文本, ASR(攻击后的受保护音频))   越小 = 目标文本越"成立"
      keep_rate     = wer_vs_orig > 0.5 的样本占比
    """
    kinds = args.attacks.split(",") if args.attacks else [
        "none", "mp3_128", "mp3_64", "aac_128", "opus_16", "resample_16k",
        "resample_8k", "noise_20db", "lpf_6k4", "speed_1.05", "crop_3s",
    ]
    per_kind = {k: [] for k in kinds}
    msha = run.metrics.get("manifest_sha256", "")
    for i, row in enumerate(rows):
        audio = _prepare(row["path"])
        adv, meta = adapter.protect_long(audio, tag=f"mx_{i}")
        ref = adapter.transcribe(audio, engine="target")
        target = meta.get("target_text") or ""
        for kind in kinds:
            # 噪声种子走 stable_seed（§5.3），否则所有样本共用同一条噪声
            seed = stable_seed("attack", msha, str(i), kind)
            attacked = resample(atk.apply_attack(adv, kind, seed=seed), audio.sr)
            got = adapter.transcribe(attacked, engine="target")
            same_len = len(attacked.wav) == len(adv.wav)
            per_kind[kind].append({
                "wer_vs_orig": wer(ref, got),
                "wer_vs_target": wer(target, got),
                # 改长度的攻击（speed/crop）下波形 SNR 没有意义，记 null 而不是负值
                "snr_db": snr_db(adv.wav, attacked.wav) if same_len else None,
            })
        print(f"[matrix] sample {i + 1}/{len(rows)} protected, {len(kinds)} attacks applied", flush=True)
        if (i + 1) % 5 == 0 or (i + 1) == len(rows):
            _conds = []
            for _k, _vals in per_kind.items():
                _keeps = [1.0 if _v["wer_vs_orig"] > 0.5 else 0.0 for _v in _vals]
                _conds.append({
                    "attack": _k,
                    "n": len(_vals),
                    "wer_vs_orig": round(mean([_v["wer_vs_orig"] for _v in _vals]), 4),
                    "wer_vs_target": round(mean([_v["wer_vs_target"] for _v in _vals]), 4),
                    "keep_rate": round(mean(_keeps), 3),
                    "snr_db": round(mean([_v["snr_db"] for _v in _vals]), 3),
                })
            run.metrics["conditions"] = _conds
            run.write()

    conditions = []
    for kind, vals in per_kind.items():
        keeps = [1.0 if v["wer_vs_orig"] > 0.5 else 0.0 for v in vals]
        cond = {
            "attack": kind,
            "n": len(vals),
            "wer_vs_orig": round(mean([v["wer_vs_orig"] for v in vals]), 4),
            "wer_vs_target": round(mean([v["wer_vs_target"] for v in vals]), 4),
            "keep_rate": round(mean(keeps), 3),
            "snr_db": round(mean([v["snr_db"] for v in vals]), 3),
        }
        conditions.append(cond)
        print(f"[matrix] {kind:>14s} wer_vs_orig={cond['wer_vs_orig']:.3f} keep={cond['keep_rate']:.2f}")
    run.metrics["conditions"] = conditions


EXPS = {"paper_table": exp_paper_table, "ablation": exp_ablation, "matrix": exp_matrix}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--manifest", default="libritts_subset")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 条（断点续跑用，采样是确定性的）")
    ap.add_argument("--device", default=CONFIG.device)
    ap.add_argument("--epochs", type=int, default=CONFIG.epochs)
    ap.add_argument("--chunk", type=float, default=CONFIG.chunk_seconds)
    ap.add_argument("--variants", default="")
    ap.add_argument("--attacks", default="")
    ap.add_argument("--timbre-mode", default=CONFIG.timbre_mode, choices=["untargeted", "targeted"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    CONFIG.device = args.device
    CONFIG.epochs = args.epochs
    CONFIG.chunk_seconds = args.chunk
    CONFIG.timbre_mode = args.timbre_mode

    rows, manifest_path = _load_manifest(args.manifest)
    if args.skip:
        rows = rows[args.skip:]
    if args.limit:
        rows = rows[: args.limit]
    bad = _verify_manifest(rows)
    if bad:
        print("manifest 校验失败：\n  " + "\n  ".join(bad[:10]))
        return 2
    print(f"manifest={manifest_path} n={len(rows)} exp={args.exp} device={CONFIG.resolve_device()}")

    run = Run(ROOT, "a001", args.exp, args.tag)
    with tee_stdout(run):
        run.dump("env.json", env_fingerprint(ROOT))
        run.dump("config.json", CONFIG.to_json())
        with open(os.path.join(run.dir, "cmd.txt"), "w", encoding="utf-8") as f:
            f.write(" ".join(sys.argv) + "\n")
        adapter = A001Adapter(CONFIG)
        adapter.load()
        run.metrics.update({
            "manifest": os.path.basename(manifest_path),
            "manifest_sha256": manifest_sha256(manifest_path),
            "n": len(rows),
            "skip": args.skip,
            "seed_policy": "stable_v1",
            "fingerprint": adapter.fingerprint(),
            "config_hash": CONFIG.hash(),
            "device": adapter.device,
        })
        EXPS[args.exp](args, adapter, rows, run)

    d = run.write()
    print(f"\nrun -> {d}")
    print(json.dumps(run.metrics.get("metrics", {}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
