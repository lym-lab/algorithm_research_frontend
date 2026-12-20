"""
Batch Benchmark Script reproducing paper Section IV-A:
  - Calibrates d-vector EER & similarity threshold on VCTK speakers
  - Evaluates white-box (AdaIN-VC / Chou's model) and optional black-box (FreeVC)
  - Computes ASR (Attack Success Rate = Speaker Verification Accuracy), PESQ, STOI
  - Saves per-sample CSV, aggregated Table I / Table II JSON, and t-SNE plot (Fig. 3)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import librosa
import numpy as np

from src.core.recoverable_ae import run_attack, run_recovery
from src.eval.metrics import evaluate_audio_quality
from src.eval.visualize import (
    plot_benchmark_bars,
    plot_mel_and_perturbation,
    plot_optimization_curves,
    plot_tsne_comparison,
    plot_tsne_three_panel,
)
from src.models.adain_vc import AdaInVCWrapper
from src.models.speaker_verifier import DVectorVerifier


import soundfile as sf


def discover_speakers(
    vctk_dir: str,
    min_utts: int = 2,
    min_dur: float = 2.0,
    max_dur: float = 4.5,
) -> Dict[str, List[str]]:
    spks: Dict[str, List[str]] = {}
    for entry in sorted(os.listdir(vctk_dir)):
        full = os.path.join(vctk_dir, entry)
        if not os.path.isdir(full):
            continue
        wavs = []
        for f in sorted(os.listdir(full)):
            if not f.lower().endswith((".wav", ".flac")):
                continue
            fp = os.path.join(full, f)
            try:
                dur = sf.info(fp).duration
            except Exception:
                continue
            if min_dur <= dur <= max_dur:
                wavs.append(fp)
        if len(wavs) >= min_utts:
            spks[entry] = wavs
    return spks


def build_triplets(
    speaker_to_files: Dict[str, List[str]],
    n_pairs: int = 20,
    seed: int = 42,
    genders: Optional[Dict[str, str]] = None,
    opposite_gender: bool = False,
) -> List[Dict[str, str]]:
    rng = np.random.default_rng(seed)
    spks = sorted(speaker_to_files.keys())
    if len(spks) < 3:
        raise ValueError(f"Need at least 3 speakers in VCTK dir, found {len(spks)}")

    content_spk = spks[0]
    rem = [s for s in spks[1:]]
    rng.shuffle(rem)

    if opposite_gender and genders:
        females = [s for s in rem if genders.get(s) == "F"]
        males = [s for s in rem if genders.get(s) == "M"]
        prot_spks = females + males
        opp_map = {s: (males if genders.get(s) == "F" else females) for s in prot_spks}
    else:
        half = len(rem) // 2
        prot_spks = rem[:half]
        tgt_spks = rem[half : half * 2]
        opp_map = None

    triplets: List[Dict[str, str]] = []
    u_files = speaker_to_files[content_spk]

    for i in range(n_pairs):
        px = prot_spks[i % len(prot_spks)]
        if opp_map is not None and opp_map[px]:
            cand_y = opp_map[px]
            py = cand_y[i % len(cand_y)]
        else:
            py = tgt_spks[i % len(tgt_spks)]
        x_list = speaker_to_files[px]
        y_list = speaker_to_files[py]
        x_wav = x_list[(i // len(prot_spks)) % len(x_list)]
        y_wav = y_list[(i // max(1, len(prot_spks))) % len(y_list)]
        u_wav = u_files[i % len(u_files)]
        x_enroll = x_list[((i // len(prot_spks)) + 1) % len(x_list)]
        triplets.append({
            "pair_id": f"pair_{i:03d}",
            "spk_x": px,
            "spk_y": py,
            "spk_u": content_spk,
            "x_wav": x_wav,
            "x_enroll_wav": x_enroll,
            "y_wav": y_wav,
            "u_wav": u_wav,
        })
    return triplets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vctk_dir", default=r"E:\speech_project\datasets\vctk_wavs")
    parser.add_argument("--adain_dir", default=r"E:\speech_project\checkpoints\adain_vc")
    parser.add_argument("--dvec_dir", default=r"E:\speech_project\checkpoints\dvector")
    parser.add_argument("--out_dir", default=r"E:\speech_project\recoverable_vc_defense\outputs\benchmark")
    parser.add_argument("--approaches", nargs="+", default=["emb", "e2e", "fb"], choices=["emb", "e2e", "fb"])
    parser.add_argument("--n_pairs", type=int, default=30)
    parser.add_argument("--n_iters", type=int, default=1500)
    parser.add_argument("--rec_iters", type=int, default=None, help="Optional separate recovery steps")
    parser.add_argument("--eps", type=float, default=0.35)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--wav_roundtrip", action="store_true")
    parser.add_argument("--eval_freevc", action="store_true")
    parser.add_argument("--opposite_gender", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    audio_dir = os.path.join(args.out_dir, "audio_cache")
    os.makedirs(audio_dir, exist_ok=True)

    spks = discover_speakers(args.vctk_dir, min_utts=2, min_dur=2.0, max_dur=4.5)
    print(f"Found {len(spks)} speakers (2.0-4.5s clips) in {args.vctk_dir}")
    genders = None
    g_path = os.path.join(args.vctk_dir, "speaker_genders.json")
    if os.path.exists(g_path):
        with open(g_path, "r", encoding="utf-8") as f:
            genders = json.load(f)

    vc = AdaInVCWrapper(args.adain_dir)
    sv = DVectorVerifier(args.dvec_dir, device=vc.device)

    freevc = None
    if args.eval_freevc:
        from src.models.freevc_wrapper import FreeVCWrapper
        print("Loading FreeVC black-box model...")
        freevc = FreeVCWrapper(device=vc.device)

    # Calibrate EER on available speakers (max 10 utts/spk)
    cal_map = {s: files[:10] for s, files in spks.items()}
    eer, threshold, _, _ = sv.calibrate_eer(cal_map, seed=args.seed)
    print(f"Calibrated d-vector on {len(cal_map)} speakers -> EER={eer:.4f}, Threshold={threshold:.4f}")

    triplets = build_triplets(
        spks, n_pairs=args.n_pairs, seed=args.seed,
        genders=genders, opposite_gender=args.opposite_gender,
    )
    summary_all: Dict[str, dict] = {
        "calibration": {"n_speakers": len(cal_map), "eer": round(eer, 4), "threshold": round(threshold, 4)},
        "config": vars(args),
        "approaches": {},
    }

    for approach in args.approaches:
        print(f"\n========== Running approach: {approach} ({args.n_pairs} pairs, {args.n_iters} iters) ==========")
        rows = []
        tsne_clean, tsne_adv, tsne_oi, tsne_ai, tsne_ri = [], [], [], [], []
        t_start = time.time()

        for idx, tr in enumerate(triplets):
            pid = tr["pair_id"]
            x_mel = vc.file_to_mel_tensor(tr["x_wav"])
            y_mel = vc.file_to_mel_tensor(tr["y_wav"])
            u_mel = vc.file_to_mel_tensor(tr["u_wav"])

            x_raw, _ = librosa.load(tr["x_wav"], sr=vc.sample_rate, mono=True)
            x_raw_trim, _ = librosa.effects.trim(x_raw, top_db=vc.preprocess_cfg["top_db"])

            atk = run_attack(
                vc.model, x_mel, y_mel, u_mel=u_mel,
                approach=approach, eps=args.eps, lam=args.lam, lr=args.lr,
                n_iters=args.n_iters, seed=args.seed + idx,
            )
            adv_wav_path = os.path.join(audio_dir, f"{approach}_{pid}_adv.wav")
            adv_wav = vc.save_mel_as_wav(atk.output_mel, adv_wav_path)

            adv_in_for_rec = vc.file_to_mel_tensor(adv_wav_path, trim=False) if args.wav_roundtrip else atk.output_mel
            rec = run_recovery(
                vc.model, adv_in_for_rec, y_mel, u_mel=u_mel, x_mel_ref=x_mel,
                approach=approach, eps=args.eps, lam=args.lam, lr=args.lr,
                n_iters=args.rec_iters or args.n_iters, seed=args.seed + 10000 + idx,
            )
            rec_wav_path = os.path.join(audio_dir, f"{approach}_{pid}_rec.wav")
            rec_wav = vc.save_mel_as_wav(rec.output_mel, rec_wav_path)

            if idx == 0:
                plot_mel_and_perturbation(
                    x_mel.cpu().numpy(), atk.output_mel.cpu().numpy(), rec.output_mel.cpu().numpy(),
                    os.path.join(args.out_dir, f"mel_diff_{approach}.png"),
                    title_prefix=f"[{approach.upper()}] ",
                )
                plot_optimization_curves(
                    atk.loss_history, atk.sim_orig_history, atk.sim_tgt_history,
                    rec.loss_history, rec.sim_orig_history, rec.sim_tgt_history,
                    log_interval=50,
                    out_path=os.path.join(args.out_dir, f"curves_{approach}.png"),
                )

            # White-box VC outputs
            oi_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_oi.wav")
            ai_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_ai.wav")
            ri_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_ri.wav")
            vc.save_mel_as_wav(vc.convert_mels(u_mel, x_mel), oi_path)
            vc.save_mel_as_wav(vc.convert_mels(u_mel, atk.output_mel), ai_path)
            vc.save_mel_as_wav(vc.convert_mels(u_mel, rec.output_mel), ri_path)

            emb_x = sv.embed_file(tr["x_wav"])
            emb_adv = sv.embed_file(adv_wav_path)
            emb_oi = sv.embed_file(oi_path)
            emb_ai = sv.embed_file(ai_path)
            emb_ri = sv.embed_file(ri_path)

            tsne_clean.append(emb_x)
            tsne_adv.append(emb_adv)
            tsne_oi.append(emb_oi)
            tsne_ai.append(emb_ai)
            tsne_ri.append(emb_ri)

            sim_oi = sv.cosine_similarity(emb_oi, emb_x)
            sim_ai = sv.cosine_similarity(emb_ai, emb_x)
            sim_ri = sv.cosine_similarity(emb_ri, emb_x)

            q_adv = evaluate_audio_quality(x_raw_trim, adv_wav, vc.sample_rate)
            q_rec = evaluate_audio_quality(x_raw_trim, rec_wav, vc.sample_rate)

            row = {
                "pair_id": pid,
                "spk_x": tr["spk_x"],
                "spk_y": tr["spk_y"],
                "chou_sim_oi": round(sim_oi, 4),
                "chou_sim_ai": round(sim_ai, 4),
                "chou_sim_ri": round(sim_ri, 4),
                "chou_asr_oi": int(sim_oi >= threshold),
                "chou_asr_ai": int(sim_ai >= threshold),
                "chou_asr_ri": int(sim_ri >= threshold),
                "chou_asr657_oi": int(sim_oi >= 0.657),
                "chou_asr657_ai": int(sim_ai >= 0.657),
                "chou_asr657_ri": int(sim_ri >= 0.657),
                "pesq_adv": round(q_adv["pesq"], 4) if q_adv["pesq"] is not None else None,
                "pesq_rec": round(q_rec["pesq"], 4) if q_rec["pesq"] is not None else None,
                "stoi_adv": round(q_adv["stoi"], 4) if q_adv["stoi"] is not None else None,
                "stoi_rec": round(q_rec["stoi"], 4) if q_rec["stoi"] is not None else None,
            }

            if freevc is not None:
                f_oi_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_oi.wav")
                f_ai_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_ai.wav")
                f_ri_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_ri.wav")
                freevc.convert_files(tr["u_wav"], tr["x_wav"], f_oi_path)
                freevc.convert_files(tr["u_wav"], adv_wav_path, f_ai_path)
                freevc.convert_files(tr["u_wav"], rec_wav_path, f_ri_path)

                f_sim_oi = sv.cosine_similarity(sv.embed_file(f_oi_path), emb_x)
                f_sim_ai = sv.cosine_similarity(sv.embed_file(f_ai_path), emb_x)
                f_sim_ri = sv.cosine_similarity(sv.embed_file(f_ri_path), emb_x)
                row.update({
                    "freevc_sim_oi": round(f_sim_oi, 4),
                    "freevc_sim_ai": round(f_sim_ai, 4),
                    "freevc_sim_ri": round(f_sim_ri, 4),
                    "freevc_asr_oi": int(f_sim_oi >= threshold),
                    "freevc_asr_ai": int(f_sim_ai >= threshold),
                    "freevc_asr_ri": int(f_sim_ri >= threshold),
                    "freevc_asr657_oi": int(f_sim_oi >= 0.657),
                    "freevc_asr657_ai": int(f_sim_ai >= 0.657),
                    "freevc_asr657_ri": int(f_sim_ri >= 0.657),
                })

            rows.append(row)
            print(
                f"  [{approach}] {idx+1}/{len(triplets)} ({tr['spk_x']}->{tr['spk_y']}) | "
                f"Chou {sim_oi:.3f}->{sim_ai:.3f}->{sim_ri:.3f} | "
                + (f"FreeVC {row['freevc_sim_oi']:.3f}->{row['freevc_sim_ai']:.3f}->{row['freevc_sim_ri']:.3f} | " if freevc else "")
                + f"PESQ {row['pesq_adv']}->{row['pesq_rec']}"
            )

        # Save per-sample CSV
        csv_path = os.path.join(args.out_dir, f"results_{approach}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Save t-SNE figures (combined + paper Fig. 3 3-panel style)
        plot_tsne_comparison(
            {
                "Clean (x)": np.array(tsne_clean),
                "Adversarial (x+d)": np.array(tsne_adv),
                "VC(OI)": np.array(tsne_oi),
                "VC(AI)": np.array(tsne_ai),
                "VC(RI)": np.array(tsne_ri),
            },
            os.path.join(args.out_dir, f"tsne_{approach}.png"),
            title=f"t-SNE Speaker Embeddings ({approach.upper()}, N={len(rows)})",
        )
        plot_tsne_three_panel(
            np.array(tsne_clean),
            np.array(tsne_adv),
            np.array(tsne_oi),
            np.array(tsne_ai),
            np.array(tsne_ri),
            os.path.join(args.out_dir, f"tsne_3panel_{approach}.png"),
            title_prefix=f"[{approach.upper()}] ",
        )

        def _mean(key: str) -> Optional[float]:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        agg = {
            "elapsed_sec": round(time.time() - t_start, 2),
            "chou_asr_pct": {
                "OI": round(100.0 * _mean("chou_asr_oi"), 2),
                "AI": round(100.0 * _mean("chou_asr_ai"), 2),
                "RI": round(100.0 * _mean("chou_asr_ri"), 2),
            },
            "chou_asr657_pct": {
                "OI": round(100.0 * _mean("chou_asr657_oi"), 2),
                "AI": round(100.0 * _mean("chou_asr657_ai"), 2),
                "RI": round(100.0 * _mean("chou_asr657_ri"), 2),
            },
            "chou_mean_sim": {
                "OI": _mean("chou_sim_oi"),
                "AI": _mean("chou_sim_ai"),
                "RI": _mean("chou_sim_ri"),
            },
            "quality": {
                "pesq_adv": _mean("pesq_adv"),
                "pesq_rec": _mean("pesq_rec"),
                "stoi_adv": _mean("stoi_adv"),
                "stoi_rec": _mean("stoi_rec"),
            },
        }
        if freevc is not None:
            agg["freevc_asr_pct"] = {
                "OI": round(100.0 * _mean("freevc_asr_oi"), 2),
                "AI": round(100.0 * _mean("freevc_asr_ai"), 2),
                "RI": round(100.0 * _mean("freevc_asr_ri"), 2),
            }
            agg["freevc_asr657_pct"] = {
                "OI": round(100.0 * _mean("freevc_asr657_oi"), 2),
                "AI": round(100.0 * _mean("freevc_asr657_ai"), 2),
                "RI": round(100.0 * _mean("freevc_asr657_ri"), 2),
            }
            agg["freevc_mean_sim"] = {
                "OI": _mean("freevc_sim_oi"),
                "AI": _mean("freevc_sim_ai"),
                "RI": _mean("freevc_sim_ri"),
            }
        summary_all["approaches"][approach] = agg

    summary_path = os.path.join(args.out_dir, "benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2, ensure_ascii=False)
    plot_benchmark_bars(summary_all, os.path.join(args.out_dir, "benchmark_bars.png"))

    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(summary_all, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
