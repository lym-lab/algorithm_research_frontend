"""Diagnostic sweep to match paper Table I & Table II dynamics and investigate over-recovery."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval.metrics import evaluate_audio_quality
from src.models.adain_vc import AdaInVCWrapper
from src.models.speaker_verifier import DVectorVerifier


def main():
    vc = AdaInVCWrapper(r"E:\speech_project\checkpoints\adain_vc")
    sv = DVectorVerifier(r"E:\speech_project\checkpoints\dvector", device=vc.device)

    x = r"E:\speech_project\datasets\vctk_wavs\p225\p225_156_mic2.wav"
    y = r"E:\speech_project\datasets\vctk_wavs\p227\p227_009_mic2.wav"
    u = r"E:\speech_project\datasets\vctk_wavs\p236\p236_435_mic2.wav"

    x_mel = vc.file_to_mel_tensor(x)
    y_mel = vc.file_to_mel_tensor(y)
    u_mel = vc.file_to_mel_tensor(u)
    x_raw, _ = librosa.load(x, sr=vc.sample_rate, mono=True)
    x_raw_trim, _ = librosa.effects.trim(x_raw, top_db=vc.preprocess_cfg["top_db"])
    emb_x = sv.embed_file(x)

    with torch.no_grad():
        org_emb = vc.model.speaker_encoder(x_mel)
        tgt_emb = vc.model.speaker_encoder(y_mel)
        oi_wav = vc.mel_tensor_to_wav(vc.convert_mels(u_mel, x_mel))
        sim_oi = sv.cosine_similarity(sv.embed_wav(oi_wav, vc.sample_rate), emb_x)
    print(f"OI dvec sim = {sim_oi:.4f}")

    def test_setting(name, eps, lr, n_iters, init_scale, rec_iters=None, rec_reg=0.0):
        rec_iters = rec_iters or n_iters
        g = torch.Generator(device=vc.device).manual_seed(42)
        ptb = torch.zeros_like(x_mel).normal_(0.0, init_scale, generator=g).requires_grad_(True)
        opt = torch.optim.Adam([ptb], lr=lr)
        crit = nn.MSELoss()
        for _ in range(n_iters):
            delta = eps * ptb.tanh() if eps > 0 else ptb
            adv = x_mel + delta
            e = vc.model.speaker_encoder(adv)
            loss = crit(e, tgt_emb) - 0.5 * crit(e, org_emb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            delta_final = (eps * ptb.tanh() if eps > 0 else ptb).detach()
            adv_mel = (x_mel + delta_final).detach()

        g2 = torch.Generator(device=vc.device).manual_seed(123)
        ptb_r = torch.zeros_like(adv_mel).normal_(0.0, init_scale, generator=g2).requires_grad_(True)
        opt_r = torch.optim.Adam([ptb_r], lr=lr)
        milestones = {}
        for step in range(1, rec_iters + 1):
            dr = eps * ptb_r.tanh() if eps > 0 else ptb_r
            rec = adv_mel - dr
            e = vc.model.speaker_encoder(rec)
            loss = -0.5 * crit(e, tgt_emb)
            if rec_reg > 0:
                loss = loss + rec_reg * dr.pow(2).mean()
            opt_r.zero_grad()
            loss.backward()
            opt_r.step()
            if step in (100, 300, 600, 1000, 1500):
                with torch.no_grad():
                    cos_x = float(F.cosine_similarity(vc.model.speaker_encoder(rec), org_emb).item())
                    res_l2 = float((delta_final - dr).norm().item())
                    milestones[step] = (round(cos_x, 4), round(res_l2, 2))
        with torch.no_grad():
            dr_final = (eps * ptb_r.tanh() if eps > 0 else ptb_r).detach()
            rec_mel = (adv_mel - dr_final).detach()

        adv_wav = vc.mel_tensor_to_wav(adv_mel)
        rec_wav = vc.mel_tensor_to_wav(rec_mel)
        ai_wav = vc.mel_tensor_to_wav(vc.convert_mels(u_mel, adv_mel))
        ri_wav = vc.mel_tensor_to_wav(vc.convert_mels(u_mel, rec_mel))
        sim_ai = sv.cosine_similarity(sv.embed_wav(ai_wav, vc.sample_rate), emb_x)
        sim_ri = sv.cosine_similarity(sv.embed_wav(ri_wav, vc.sample_rate), emb_x)
        qa = evaluate_audio_quality(x_raw_trim, adv_wav, vc.sample_rate)
        qr = evaluate_audio_quality(x_raw_trim, rec_wav, vc.sample_rate)
        pa, pr = qa["pesq"] or 0.0, qr["pesq"] or 0.0
        sa, sr_ = qa["stoi"] or 0.0, qr["stoi"] or 0.0
        print(
            f"[{name}] dL2={delta_final.norm().item():.1f}->resL2={(delta_final - dr_final).norm().item():.1f} | "
            f"dvec OI={sim_oi:.3f} AI={sim_ai:.3f} RI={sim_ri:.3f} | "
            f"PESQ a={pa:.2f} r={pr:.2f} | STOI a={sa:.3f} r={sr_:.3f}"
        )
        print("   rec milestones (step: cos_x, resL2):", milestones)

    test_setting("noTanh_init0.01_lr1e-3_1500", eps=0.0, lr=0.001, n_iters=1500, init_scale=0.01)
    test_setting("tanh0.3_init1.0_lr1e-3_1500", eps=0.3, lr=0.001, n_iters=1500, init_scale=1.0)
    test_setting("tanh0.3_init0.01_lr1e-3_1500", eps=0.3, lr=0.001, n_iters=1500, init_scale=0.01)
    test_setting("tanh0.5_init0.01_lr1e-3_1500", eps=0.5, lr=0.001, n_iters=1500, init_scale=0.01)
    test_setting("tanh0.5_init0.01_lr1e-3_rec400", eps=0.5, lr=0.001, n_iters=1500, init_scale=0.01, rec_iters=400)
    test_setting("tanh0.5_init0.01_lr1e-3_reg0.5", eps=0.5, lr=0.001, n_iters=1500, init_scale=0.01, rec_reg=0.5)


if __name__ == "__main__":
    main()
