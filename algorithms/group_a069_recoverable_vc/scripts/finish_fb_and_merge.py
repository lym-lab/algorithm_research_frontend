"""
Resume `fb` from cached audio pairs (skipping pairs whose wavs already exist in audio_cache),
complete remaining pairs, and merge emb + e2e + fb into unified benchmark_summary.json & benchmark_bars.png.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import librosa
import numpy as np

from src.core.recoverable_ae import run_attack, run_recovery
from src.eval.benchmark import build_triplets, discover_speakers
from src.eval.metrics import evaluate_audio_quality
from src.eval.visualize import (
    plot_benchmark_bars,
    plot_tsne_comparison,
    plot_tsne_three_panel,
)
from src.models.adain_vc import AdaInVCWrapper
from src.models.freevc_wrapper import FreeVCWrapper
from src.models.speaker_verifier import DVectorVerifier


def summarize_csv(csv_path: str) -> dict:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def m(k):
        vals = [float(r[k]) for r in rows if r.get(k) not in (None, "", "None")]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "n_pairs": len(rows),
        "chou_asr_pct": {
            "OI": round(100.0 * m("chou_asr_oi"), 2),
            "AI": round(100.0 * m("chou_asr_ai"), 2),
            "RI": round(100.0 * m("chou_asr_ri"), 2),
        },
        "chou_asr657_pct": {
            "OI": round(100.0 * m("chou_asr657_oi"), 2),
            "AI": round(100.0 * m("chou_asr657_ai"), 2),
            "RI": round(100.0 * m("chou_asr657_ri"), 2),
        },
        "chou_mean_sim": {
            "OI": m("chou_sim_oi"),
            "AI": m("chou_sim_ai"),
            "RI": m("chou_sim_ri"),
        },
        "freevc_asr_pct": {
            "OI": round(100.0 * m("freevc_asr_oi"), 2),
            "AI": round(100.0 * m("freevc_asr_ai"), 2),
            "RI": round(100.0 * m("freevc_asr_ri"), 2),
        },
        "freevc_asr657_pct": {
            "OI": round(100.0 * m("freevc_asr657_oi"), 2),
            "AI": round(100.0 * m("freevc_asr657_ai"), 2),
            "RI": round(100.0 * m("freevc_asr657_ri"), 2),
        },
        "freevc_mean_sim": {
            "OI": m("freevc_sim_oi"),
            "AI": m("freevc_sim_ai"),
            "RI": m("freevc_sim_ri"),
        },
        "quality": {
            "pesq_adv": m("pesq_adv"),
            "pesq_rec": m("pesq_rec"),
            "stoi_adv": m("stoi_adv"),
            "stoi_rec": m("stoi_rec"),
        },
    }


def main():
    vctk_dir = r"E:\speech_project\datasets\vctk_wavs"
    out_dir = r"E:\speech_project\recoverable_vc_defense\outputs\benchmark_full_20"
    audio_dir = os.path.join(out_dir, "audio_cache")

    spks = discover_speakers(vctk_dir, min_utts=2, min_dur=2.0, max_dur=4.5)
    with open(os.path.join(vctk_dir, "speaker_genders.json"), "r", encoding="utf-8") as f:
        genders = json.load(f)
    triplets = build_triplets(spks, n_pairs=20, seed=42, genders=genders, opposite_gender=True)

    vc = AdaInVCWrapper(r"E:\speech_project\checkpoints\adain_vc")
    sv = DVectorVerifier(r"E:\speech_project\checkpoints\dvector", device=vc.device)
    freevc = FreeVCWrapper(device=vc.device)

    cal_map = {s: files[:10] for s, files in spks.items()}
    eer, threshold, _, _ = sv.calibrate_eer(cal_map, seed=42)
    print(f"Calibrated d-vector -> EER={eer:.4f}, Threshold={threshold:.4f}")

    approach = "fb"
    rows = []
    tsne_clean, tsne_adv, tsne_oi, tsne_ai, tsne_ri = [], [], [], [], []
    t_start = time.time()

    for idx, tr in enumerate(triplets):
        pid = tr["pair_id"]
        adv_wav_path = os.path.join(audio_dir, f"{approach}_{pid}_adv.wav")
        rec_wav_path = os.path.join(audio_dir, f"{approach}_{pid}_rec.wav")
        oi_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_oi.wav")
        ai_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_ai.wav")
        ri_path = os.path.join(audio_dir, f"{approach}_{pid}_chou_ri.wav")
        f_oi_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_oi.wav")
        f_ai_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_ai.wav")
        f_ri_path = os.path.join(audio_dir, f"{approach}_{pid}_freevc_ri.wav")

        x_raw, _ = librosa.load(tr["x_wav"], sr=vc.sample_rate, mono=True)
        x_raw_trim, _ = librosa.effects.trim(x_raw, top_db=vc.preprocess_cfg["top_db"])

        all_cached = all(
            os.path.exists(p)
            for p in [adv_wav_path, rec_wav_path, oi_path, ai_path, ri_path, f_oi_path, f_ai_path, f_ri_path]
        )

        if all_cached:
            adv_wav, _ = librosa.load(adv_wav_path, sr=vc.sample_rate, mono=True)
            rec_wav, _ = librosa.load(rec_wav_path, sr=vc.sample_rate, mono=True)
            tag = "CACHED"
        else:
            x_mel = vc.file_to_mel_tensor(tr["x_wav"])
            y_mel = vc.file_to_mel_tensor(tr["y_wav"])
            u_mel = vc.file_to_mel_tensor(tr["u_wav"])

            atk = run_attack(
                vc.model, x_mel, y_mel, u_mel=u_mel,
                approach=approach, eps=0.35, lam=0.5, lr=0.001, n_iters=1500, seed=42 + idx,
            )
            adv_wav = vc.save_mel_as_wav(atk.output_mel, adv_wav_path)

            rec = run_recovery(
                vc.model, atk.output_mel, y_mel, u_mel=u_mel, x_mel_ref=x_mel,
                approach=approach, eps=0.35, lam=0.5, lr=0.001, n_iters=1500, seed=10042 + idx,
            )
            rec_wav = vc.save_mel_as_wav(rec.output_mel, rec_wav_path)

            vc.save_mel_as_wav(vc.convert_mels(u_mel, x_mel), oi_path)
            vc.save_mel_as_wav(vc.convert_mels(u_mel, atk.output_mel), ai_path)
            vc.save_mel_as_wav(vc.convert_mels(u_mel, rec.output_mel), ri_path)

            freevc.convert_files(tr["u_wav"], tr["x_wav"], f_oi_path)
            freevc.convert_files(tr["u_wav"], adv_wav_path, f_ai_path)
            freevc.convert_files(tr["u_wav"], rec_wav_path, f_ri_path)
            tag = "COMPUTED"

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
        f_sim_oi = sv.cosine_similarity(sv.embed_file(f_oi_path), emb_x)
        f_sim_ai = sv.cosine_similarity(sv.embed_file(f_ai_path), emb_x)
        f_sim_ri = sv.cosine_similarity(sv.embed_file(f_ri_path), emb_x)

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
            "freevc_sim_oi": round(f_sim_oi, 4),
            "freevc_sim_ai": round(f_sim_ai, 4),
            "freevc_sim_ri": round(f_sim_ri, 4),
            "freevc_asr_oi": int(f_sim_oi >= threshold),
            "freevc_asr_ai": int(f_sim_ai >= threshold),
            "freevc_asr_ri": int(f_sim_ri >= threshold),
            "freevc_asr657_oi": int(f_sim_oi >= 0.657),
            "freevc_asr657_ai": int(f_sim_ai >= 0.657),
            "freevc_asr657_ri": int(f_sim_ri >= 0.657),
        }
        rows.append(row)
        print(
            f"  [fb:{tag}] {idx+1}/20 ({tr['spk_x']}->{tr['spk_y']}) | "
            f"Chou {sim_oi:.3f}->{sim_ai:.3f}->{sim_ri:.3f} | "
            f"FreeVC {f_sim_oi:.3f}->{f_sim_ai:.3f}->{f_sim_ri:.3f} | "
            f"PESQ {row['pesq_adv']}->{row['pesq_rec']}"
        )

    fb_csv = os.path.join(out_dir, "results_fb.csv")
    with open(fb_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_tsne_comparison(
        {
            "Clean (x)": np.array(tsne_clean),
            "Adversarial (x+d)": np.array(tsne_adv),
            "VC(OI)": np.array(tsne_oi),
            "VC(AI)": np.array(tsne_ai),
            "VC(RI)": np.array(tsne_ri),
        },
        os.path.join(out_dir, "tsne_fb.png"),
        title=f"t-SNE Speaker Embeddings (FB, N={len(rows)})",
    )
    plot_tsne_three_panel(
        np.array(tsne_clean), np.array(tsne_adv),
        np.array(tsne_oi), np.array(tsne_ai), np.array(tsne_ri),
        os.path.join(out_dir, "tsne_3panel_fb.png"),
        title_prefix="[FB] ",
    )

    summary_all = {
        "calibration": {"n_speakers": len(cal_map), "eer": round(eer, 4), "threshold": round(threshold, 4)},
        "config": {"n_pairs": 20, "n_iters": 1500, "eps": 0.35, "lam": 0.5, "lr": 0.001, "opposite_gender": True},
        "approaches": {
            "emb": summarize_csv(os.path.join(out_dir, "results_emb.csv")),
            "e2e": summarize_csv(os.path.join(out_dir, "results_e2e.csv")),
            "fb": summarize_csv(fb_csv),
        },
    }
    summary_path = os.path.join(out_dir, "benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2, ensure_ascii=False)
    plot_benchmark_bars(summary_all, os.path.join(out_dir, "benchmark_bars.png"))

    print(f"\nALL 3 APPROACHES MERGED in {time.time() - t_start:.1f}s!")
    print(json.dumps(summary_all, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
