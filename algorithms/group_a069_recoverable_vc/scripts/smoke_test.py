"""
End-to-end Day 1 Smoke Test:
1. Loads AdaIN-VC (Chou's model) & independent d-vector verifier
2. Runs clean VC (OI), attack (x -> x+delta -> AI), recovery (x+delta -> x+delta-delta' -> RI)
   for embedding / end-to-end / feedback approaches
3. Prints speaker verification cosine similarities, PESQ, STOI, and saves audio + plots.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import librosa
import numpy as np

from src.core.recoverable_ae import run_attack, run_recovery
from src.eval.metrics import evaluate_audio_quality
from src.eval.visualize import plot_mel_and_perturbation, plot_optimization_curves
from src.models.adain_vc import AdaInVCWrapper
from src.models.speaker_verifier import DVectorVerifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adain_dir", default=r"E:\speech_project\checkpoints\adain_vc")
    parser.add_argument("--dvec_dir", default=r"E:\speech_project\checkpoints\dvector")
    parser.add_argument("--x_wav", required=True, help="Protected speaker utterance x")
    parser.add_argument("--y_wav", required=True, help="Target reference speaker utterance y")
    parser.add_argument("--u_wav", required=True, help="Content utterance u")
    parser.add_argument("--out_dir", default=r"E:\speech_project\recoverable_vc_defense\outputs\smoke_test")
    parser.add_argument("--approach", choices=["emb", "e2e", "fb"], default="emb")
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--n_iters", type=int, default=500)
    parser.add_argument("--wav_roundtrip", action="store_true", help="Re-encode adv audio through wav before recovery")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    print(f"[1/5] Loading AdaIN-VC from {args.adain_dir} ...")
    vc = AdaInVCWrapper(args.adain_dir)
    print(f"      Device: {vc.device}, SR: {vc.sample_rate}")

    print(f"[2/5] Loading d-vector verifier from {args.dvec_dir} ...")
    sv = DVectorVerifier(args.dvec_dir, device=vc.device)

    x_mel = vc.file_to_mel_tensor(args.x_wav)
    y_mel = vc.file_to_mel_tensor(args.y_wav)
    u_mel = vc.file_to_mel_tensor(args.u_wav)

    # Clean mel2wav reconstruction as reference for fair PESQ/STOI comparison + raw wav
    x_raw, _ = librosa.load(args.x_wav, sr=vc.sample_rate, mono=True)
    x_raw_trim, _ = librosa.effects.trim(x_raw, top_db=vc.preprocess_cfg["top_db"])
    x_recon_wav = vc.save_mel_as_wav(x_mel, os.path.join(args.out_dir, "x_clean_recon.wav"))

    print(f"[3/5] Running Attack ({args.approach}, n_iters={args.n_iters}, eps={args.eps}, lam={args.lam}) ...")
    t_atk = time.time()
    atk_res = run_attack(
        vc.model, x_mel, y_mel, u_mel=u_mel,
        approach=args.approach, eps=args.eps, lam=args.lam, lr=args.lr, n_iters=args.n_iters,
    )
    atk_sec = time.time() - t_atk
    adv_wav_path = os.path.join(args.out_dir, f"x_protected_{args.approach}.wav")
    adv_wav = vc.save_mel_as_wav(atk_res.output_mel, adv_wav_path)

    if args.wav_roundtrip:
        adv_mel_for_rec = vc.file_to_mel_tensor(adv_wav_path, trim=False)
    else:
        adv_mel_for_rec = atk_res.output_mel

    print(f"[4/5] Running Recovery ({args.approach}, wav_roundtrip={args.wav_roundtrip}) ...")
    t_rec = time.time()
    rec_res = run_recovery(
        vc.model, adv_mel_for_rec, y_mel, u_mel=u_mel, x_mel_ref=x_mel,
        approach=args.approach, eps=args.eps, lam=args.lam, lr=args.lr, n_iters=args.n_iters,
    )
    rec_sec = time.time() - t_rec
    rec_wav_path = os.path.join(args.out_dir, f"x_recovered_{args.approach}.wav")
    rec_wav = vc.save_mel_as_wav(rec_res.output_mel, rec_wav_path)

    print("[5/5] Running VC conversion (OI / AI / RI) & d-vector evaluation ...")
    vc_oi_mel = vc.convert_mels(u_mel, x_mel)
    vc_ai_mel = vc.convert_mels(u_mel, atk_res.output_mel)
    vc_ri_mel = vc.convert_mels(u_mel, rec_res.output_mel)

    oi_path = os.path.join(args.out_dir, f"vc_oi_{args.approach}.wav")
    ai_path = os.path.join(args.out_dir, f"vc_ai_{args.approach}.wav")
    ri_path = os.path.join(args.out_dir, f"vc_ri_{args.approach}.wav")
    vc.save_mel_as_wav(vc_oi_mel, oi_path)
    vc.save_mel_as_wav(vc_ai_mel, ai_path)
    vc.save_mel_as_wav(vc_ri_mel, ri_path)

    emb_x = sv.embed_file(args.x_wav)
    emb_y = sv.embed_file(args.y_wav)
    emb_oi = sv.embed_file(oi_path)
    emb_ai = sv.embed_file(ai_path)
    emb_ri = sv.embed_file(ri_path)

    # Quality metrics vs trimmed clean wav AND vs mel-reconstructed clean wav
    q_adv_raw = evaluate_audio_quality(x_raw_trim, adv_wav, vc.sample_rate)
    q_rec_raw = evaluate_audio_quality(x_raw_trim, rec_wav, vc.sample_rate)
    q_adv_recon = evaluate_audio_quality(x_recon_wav, adv_wav, vc.sample_rate)
    q_rec_recon = evaluate_audio_quality(x_recon_wav, rec_wav, vc.sample_rate)

    plot_mel_and_perturbation(
        x_mel.cpu().numpy(),
        atk_res.output_mel.cpu().numpy(),
        rec_res.output_mel.cpu().numpy(),
        os.path.join(args.out_dir, f"mel_diff_{args.approach}.png"),
        title_prefix=f"[{args.approach.upper()}] ",
    )
    plot_optimization_curves(
        atk_res.loss_history, atk_res.sim_orig_history, atk_res.sim_tgt_history,
        rec_res.loss_history, rec_res.sim_orig_history, rec_res.sim_tgt_history,
        log_interval=50,
        out_path=os.path.join(args.out_dir, f"curves_{args.approach}.png"),
    )

    summary = {
        "approach": args.approach,
        "eps": args.eps,
        "lam": args.lam,
        "n_iters": args.n_iters,
        "wav_roundtrip": args.wav_roundtrip,
        "timing_sec": {"attack": round(atk_sec, 2), "recovery": round(rec_sec, 2), "total": round(time.time() - t0, 2)},
        "dvector_sim_to_x": {
            "OI_clean_vc": round(sv.cosine_similarity(emb_oi, emb_x), 4),
            "AI_protected_vc": round(sv.cosine_similarity(emb_ai, emb_x), 4),
            "RI_recovered_vc": round(sv.cosine_similarity(emb_ri, emb_x), 4),
        },
        "dvector_sim_to_y": {
            "OI_clean_vc": round(sv.cosine_similarity(emb_oi, emb_y), 4),
            "AI_protected_vc": round(sv.cosine_similarity(emb_ai, emb_y), 4),
            "RI_recovered_vc": round(sv.cosine_similarity(emb_ri, emb_y), 4),
        },
        "quality_vs_raw_wav": {"adv": q_adv_raw, "rec": q_rec_raw},
        "quality_vs_clean_recon": {"adv": q_adv_recon, "rec": q_rec_recon},
    }
    report_path = os.path.join(args.out_dir, f"report_{args.approach}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== SMOKE TEST SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
