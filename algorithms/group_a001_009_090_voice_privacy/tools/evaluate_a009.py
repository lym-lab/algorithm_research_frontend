"""a009（Enkidu）评测：UFP 一次性训练 + 实时叠加，测 RTC / 可懂度 / 声纹漂移 / 噪声档位。

与 a001 的 evaluate.py 分开，因为 a009 多了一个"训练通用扰动"的阶段（语义不同）。
指标口径（papers/a009/repro.md 会写清）：
  secs      = cos(E(x), E(x̃))，ECAPA 余弦；论文的 UFP 训练目标就是压这个
  reject    = secs < 0.2922（论文 Table 3 的 ECAPA EER 阈值）→ 视作"验证失败/保护成功"
  spr_proxy = mean(reject)，**代理指标**：论文 SPR 还要经过 TTS 克隆，这里没有 TTS
  wer       = Whisper(原音转写) vs Whisper(保护后转写)，对应论文"可懂度不变"的说法
  rtc       = 处理时间 / 音频时长（论文 Figure 3 的口径）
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
from src.core.io import Audio, load_audio, manifest_sha256, read_manifest, resample, save_audio  # noqa: E402
from src.core.metrics import cer, mean, pesq_score, snr_db, stoi_score, wer  # noqa: E402
from src.core.runner import Run, env_fingerprint, tee_stdout  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    d = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / d)


def _clean(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if not np.isfinite(f) else round(f, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="libritts_subset")
    ap.add_argument("--train", type=int, default=CONFIG.enkidu_train_samples)
    ap.add_argument("--test", type=int, default=4)
    ap.add_argument("--steps", type=int, default=CONFIG.enkidu_steps)
    ap.add_argument("--device", default=CONFIG.device)
    ap.add_argument("--levels", default="0.1,0.2,0.3,0.4,0.5,0.7,1.0")
    ap.add_argument("--asv", default="ecapa", help="逗号分隔：ecapa,xvector,resnet,campplus,eres2net")
    ap.add_argument("--thresholds", default="", help="可选：重标定阈值 JSON（calibrate_asv_thresholds.py 输出）")
    ap.add_argument("--load-ufp", default="", help="可选：显式加载外部 UFP (.npz)，用于跨说话人冷启动评测（跳过 fit）")
    ap.add_argument("--align", default="", help="可选：覆盖 E2E_A009_ALIGN（upstream/paper/paper_band/paper_band_gate/paper_plus）")
    ap.add_argument("--save-train-protected", action="store_true", help="同时导出训练集受保护音频到 run/audio_train/")
    ap.add_argument("--skip-sweep", action="store_true", help="跳过噪声档位扫参（加速主实验）")
    ap.add_argument("--skip-whisper", action="store_true", help="跳过 Whisper 转写（纯测 UFP/ASV 时加速）")
    ap.add_argument("--lang", default="en", help="Whisper 转写语言（Table 7 中文填 zh，法语填 fr）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    CONFIG.device = args.device
    CONFIG.enkidu_steps = args.steps
    CONFIG.enkidu_train_samples = args.train  # UFP 缓存名要按训练条数区分，否则会误用别的缓存
    if args.align:
        CONFIG.enkidu_align = args.align

    path = os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl")
    rows = read_manifest(path)
    # UFP 缓存要按数据划分区分，否则会复用别的说话人训出来的扰动
    CONFIG.enkidu_ufp_tag = manifest_sha256(path)[:8]
    # 论文口径（a009 §5.1）：单个说话人的 70 条训 UFP / 30 条测，manifest 里已标好 split。
    # 老 manifest（全 test、无划分）退回"前 train 条训、后 test 条测"的旧行为。
    if any(r.get("split") in ("train", "test") for r in rows):
        train_rows = [r for r in rows if r.get("split") == "train"][: args.train]
        test_rows = [r for r in rows if r.get("split") == "test"][: args.test]
    else:
        train_rows, test_rows = rows[: args.train], rows[args.train: args.train + args.test]
    spks = sorted({r.get("spk", "?") for r in rows})
    print(f"manifest n={len(rows)} spk={spks[:4]}{'…' if len(spks) > 4 else ''} "
          f"train={len(train_rows)} test={len(test_rows)} steps={args.steps}")

    run = Run(ROOT, "a009", "paper_table", args.tag)
    with tee_stdout(run):
        run.dump("env.json", env_fingerprint(ROOT))
        run.dump("config.json", CONFIG.to_json())
        open(os.path.join(run.dir, "cmd.txt"), "w", encoding="utf-8").write(" ".join(sys.argv) + "\n")

        ad = A009Adapter(CONFIG)
        ad.load()
        from src.core.metrics import SpeakerEmbedder

        # 论文 Table 2/3 需要 5 个 ASV；这里按 --asv 加载（默认只用 ECAPA）
        from src.core.asv import THRESHOLDS, get as get_asv

        asv_names = [n.strip() for n in args.asv.split(",") if n.strip()]
        asvs = {n: get_asv(n, ad.device) for n in asv_names}
        thresholds = dict(THRESHOLDS)
        if args.thresholds and os.path.exists(args.thresholds):
            cal = json.load(open(args.thresholds, encoding="utf-8"))
            cal_map = cal.get("thresholds", cal)
            for k, v in cal_map.items():
                if isinstance(v, (int, float)):
                    thresholds[k] = float(v)
        primary = asv_names[0]
        print(f"[asv] {asv_names} thresholds=" + ", ".join(f"{n}:{thresholds[n]:.4f}" for n in asv_names))

        emb = SpeakerEmbedder.get(device=ad.device, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))

        if args.load_ufp:
            ufp_p = args.load_ufp if os.path.isabs(args.load_ufp) else os.path.join(ROOT, args.load_ufp)
            if not ad.load_ufp(ufp_p):
                raise FileNotFoundError(f"--load-ufp 指定的文件不存在: {ufp_p}")
            fit_meta = {**ad.fit_meta, "cold_start": True, "align": CONFIG.enkidu_align}
            print(f"[fit] 外部加载 UFP（冷启动模式）: {fit_meta}")
        elif ad.load_ufp():
            fit_meta = ad.fit_meta
            print(f"[fit] 复用缓存 UFP: {fit_meta}")
        else:
            train_audios = [load_audio(os.path.join(ROOT, r["path"]), sr=16000) for r in train_rows]
            fit_meta = ad.fit(train_audios, tag=f"n{args.train}s{args.steps}")
            print(f"[fit] {fit_meta}")
        ad.warmup()  # 首次 CUDA 调用 143 ms，不预热 RTC 会高估 300 倍

        # ---- 域内（训练集）声纹漂移：论文的"用户特定 UFP"设定 ----
        in_domain = []
        train_audio_dir = os.path.join(run.dir, "audio_train")
        if args.save_train_protected and train_rows:
            os.makedirs(train_audio_dir, exist_ok=True)
        for ti, r in enumerate(train_rows):
            xx = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
            xp, _m = ad.apply(xx)
            if args.save_train_protected:
                save_audio(os.path.join(train_audio_dir, f"{ti:02d}_protected.wav"), xp)
            s = _cos(emb.embed(xx.wav, 16000), emb.embed(xp.wav, 16000))
            in_domain.append(s)
        if in_domain:
            print(f"[in-domain] secs={mean(in_domain):.4f} "
                  f"reject={mean([1.0 if s < thresholds['ecapa'] else 0.0 for s in in_domain]):.2f}")
        else:
            print("[in-domain] skipped (train=0 / cold-start mode)")

        # ---- 默认档位：逐条保护 + 落盘受保护音频（供 tts_clone / spr_dpr / mos_proxy 使用）+ 指标 ----
        audio_dir = os.path.join(run.dir, "audio")
        os.makedirs(audio_dir, exist_ok=True)
        samples = []
        for i, r in enumerate(test_rows):
            x = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
            xp, meta = ad.apply(x)
            out_wav = os.path.join(audio_dir, f"{i:02d}_protected.wav")
            save_audio(out_wav, xp)
            if args.skip_whisper:
                ref, hyp = "", ""
                w_val, c_val = float("nan"), float("nan")
            else:
                ref = ad.transcribe(x, language=args.lang)
                hyp = ad.transcribe(xp, language=args.lang)
                w_val = round(wer(ref, hyp), 4)
                c_val = round(cer(ref, hyp), 4)
            e0 = emb.embed(x.wav, 16000)
            e1 = emb.embed(xp.wav, 16000)
            secs = _cos(e0, e1)
            secs_by = {n: asvs[n].similarity(x.wav, xp.wav) for n in asv_names}
            rec = {
                "id": i, "path": r["path"],
                "protected_path": os.path.relpath(out_wav, ROOT).replace("\\", "/"),
                "dur": round(x.duration, 3),
                "snr_db": _clean(meta["snr_db"]),
                "pesq": _clean(pesq_score(x.wav, xp.wav, 16000)),
                "stoi": _clean(stoi_score(x.wav, xp.wav, 16000)),
                "secs": round(secs, 4),
                "reject": bool(secs < thresholds["ecapa"]),
                "secs_asv": {n: round(v, 4) for n, v in secs_by.items()},
                "reject_asv": {n: bool(secs_by[n] < thresholds[n]) for n in asv_names},
                "wer": _clean(w_val),
                "cer": _clean(c_val),
                "rtc_gpu": round(meta["rtc"], 6),
                "ref_text": ref.strip(), "prot_text": hyp.strip(),
            }
            samples.append(rec)
            print(f"[{i+1}/{len(test_rows)}] secs={rec['secs']:.3f} pesq={rec['pesq']} stoi={rec['stoi']} "
                  f"snr={rec['snr_db']} wer={rec['wer']} cer={rec['cer']} rtc={rec['rtc_gpu']}")

        # ---- 长音频 RTC 曲线（把样例平铺到 1/5/10/30/60 s，GPU）----
        rtc_curve = []
        if test_rows:
            base = load_audio(os.path.join(ROOT, test_rows[0]["path"]), sr=16000).wav
            for sec in (1, 5, 10, 30, 60):
                n = int(sec * 16000)
                reps = int(np.ceil(n / len(base)))
                long_wav = np.tile(base, reps)[:n].astype(np.float32)
                times = []
                for _ in range(3):
                    _o, mm = ad.apply(Audio(wav=long_wav, sr=16000))
                    times.append(mm["elapsed_s"])
                rtc_curve.append({"dur": sec, "rtc_gpu": round(float(np.mean(times)) / sec, 6)})

        # ---- CPU 上的 RTC（论文的"CPU 也能实时"）----
        rtc_cpu = None
        if test_rows:
            x0 = load_audio(os.path.join(ROOT, test_rows[0]["path"]), sr=16000)
            dev = ad.device
            ad.set_device("cpu")
            try:
                _out, m_cpu = ad.apply(x0)
                rtc_cpu = round(m_cpu["rtc"], 6)
            finally:
                ad.set_device(dev)
            print(f"[rtc] cpu={rtc_cpu} curve={rtc_curve}")

        # ---- 噪声档位（论文 Table 4 的代理版）----
        levels = [float(v) for v in args.levels.split(",")]
        sweep = []
        if not args.skip_sweep:
            for lv in levels:
                vals = []
                for r in test_rows:
                    xx = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
                    xp, _m = ad.apply(xx, noise_level=lv)
                    s = _cos(emb.embed(xx.wav, 16000), emb.embed(xp.wav, 16000))
                    vals.append({"secs": s, "stoi": stoi_score(xx.wav, xp.wav, 16000),
                                 "snr": snr_db(xx.wav, xp.wav)})
                sweep.append({
                    "noise_level": lv,
                    "secs": round(mean([v["secs"] for v in vals]), 4),
                    "reject_rate": round(mean([1.0 if v["secs"] < thresholds["ecapa"] else 0.0 for v in vals]), 3),
                    "stoi": _clean(mean([v["stoi"] for v in vals])),
                    "snr_db": _clean(mean([v["snr"] for v in vals])),
                })
                print(f"[sweep] level={lv} secs={sweep[-1]['secs']} reject={sweep[-1]['reject_rate']} stoi={sweep[-1]['stoi']}")

        run.metrics.update({
            "manifest": os.path.basename(path),
            "manifest_sha256": manifest_sha256(path),
            "n": len(samples),
            "seed_policy": "stable_v1",
            "fingerprint": ad.fingerprint(),
            "config_hash": CONFIG.hash(),
            "device": ad.device,
            "thresholds_used": {n: thresholds[n] for n in asv_names},
            "fit": fit_meta,
            "metrics": {
                "secs": round(mean([s["secs"] for s in samples]), 4),
                "secs_in_domain": round(mean(in_domain), 4) if in_domain else None,
                "spr_proxy": round(mean([1.0 if s["reject"] else 0.0 for s in samples]), 3),
                "spr_proxy_in_domain": (
                    round(mean([1.0 if s < thresholds["ecapa"] else 0.0 for s in in_domain]), 3)
                    if in_domain else None
                ),
                # 每个 ASV 的拒绝率（**仍是代理**：没有 TTS 克隆，不是论文 Eq.4/5 的 SPR）
                "spr_proxy_by_asv": {
                    n: round(mean([1.0 if s["reject_asv"][n] else 0.0 for s in samples]), 3)
                    for n in asv_names
                },
                "secs_by_asv": {
                    n: round(mean([s["secs_asv"][n] for s in samples]), 4) for n in asv_names
                },
                "pesq": _clean(mean([s["pesq"] for s in samples])),
                "stoi": _clean(mean([s["stoi"] for s in samples])),
                "snr_db": _clean(mean([s["snr_db"] for s in samples])),
                "wer": _clean(mean([s["wer"] for s in samples])),
                "cer": _clean(mean([s["cer"] for s in samples])),
                "rtc_gpu": round(mean([s["rtc_gpu"] for s in samples]), 6),
                "rtc_cpu": rtc_cpu,
            },
            "in_domain_secs": [round(float(s), 4) for s in in_domain],
            "samples": samples,
            "rtc_curve": rtc_curve,
            "noise_sweep": sweep,
        })

    d = run.write()
    print(f"\nrun -> {d}")
    print(json.dumps(run.metrics["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
