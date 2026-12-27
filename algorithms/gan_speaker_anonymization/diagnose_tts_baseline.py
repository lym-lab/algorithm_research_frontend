import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.tts import InferenceTTS

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = ROOT / "results" / "diagnosis_baseline"
PHRASE = "The quick brown fox jumps over the lazy dog."


def mel_stats(name, mel):
    mel = mel.detach().cpu().float()
    thirds = torch.chunk(mel, 3, dim=0)
    print(f"[MEL] {name}: shape={tuple(mel.shape)}, mean={mel.mean():.4f}, std={mel.std():.4f}, min={mel.min():.4f}, max={mel.max():.4f}")
    for i, part in enumerate(thirds):
        print(f"[MEL] {name} part{i + 1}: mean={part.mean():.4f}, std={part.std():.4f}, min={part.min():.4f}, max={part.max():.4f}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=ROOT / "models",
        results_dir=OUT_DIR,
        device=DEVICE,
        data_dir=ROOT / "data" / "diagnosis",
        output_sr=48000,
    )
    model = tts.model
    device = DEVICE

    ckpt = torch.load(
        ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt",
        map_location="cpu"
    )
    ckpt_keys = set(ckpt["model"].keys())
    model_keys = set(model.phone2mel.state_dict().keys())
    print("[CKPT] checkpoint keys:", len(ckpt_keys), "model keys:", len(model_keys))
    print("[CKPT] missing in model:", sorted(ckpt_keys - model_keys))
    print("[CKPT] random in model:", sorted(model_keys - ckpt_keys))
    for key in sorted(ckpt_keys & model_keys):
        if tuple(ckpt["model"][key].shape) != tuple(model.phone2mel.state_dict()[key].shape):
            print(f"[SHAPE MISMATCH] {key}: ckpt={tuple(ckpt['model'][key].shape)} model={tuple(model.phone2mel.state_dict()[key].shape)}")

    default_emb = model.default_utterance_embedding.to(device)
    phone_frontend = model.text2phone

    espeak_phones = phone_frontend.get_phone_string(
        text=PHRASE,
        include_eos_symbol=True,
        for_feature_extraction=True
    )
    print("[PHONES] espeak phrase:", espeak_phones)

    cases = [
        ("plain_phrase", PHRASE, False),
        ("espeak_phones_phrase", espeak_phones, True),
        ("jes_phoneme", "jes.", True),
        ("hello_plain", "Hello world.", False),
    ]

    for label, text, is_phoneme in cases:
        phones = phone_frontend.string_to_tensor(
            text,
            input_phonemes=is_phoneme
        ).to(device)
        print(f"[TEXT] {label}: phones={len(phones)}, feature_dim={phones.shape[-1]}")

        mel, durations, pitch, energy = model.phone2mel(
            phones,
            return_duration_pitch_energy=True,
            utterance_embedding=default_emb,
            durations=None,
            pitch=None,
            energy=None,
            lang_id=model.lang_id
        )
        mel_stats(label, mel)
        print(
            f"[DUR] {label}: frames={int(durations.sum().item())}, "
            f"dur_mean={durations.float().mean():.3f}, dur_min={durations.min():.3f}, dur_max={durations.max():.3f}"
        )
        print(
            f"[VAR] {label}: pitch_mean={pitch.float().mean():.3f}, pitch_std={pitch.float().std():.3f}, "
            f"energy_mean={energy.float().mean():.3f}, energy_std={energy.float().std():.3f}"
        )

        model.default_utterance_embedding = default_emb
        wav = model(text=text, text_is_phonemes=is_phoneme)
        wav_np = wav.detach().cpu().numpy()
        out_path = OUT_DIR / f"{label}.wav"
        sf.write(out_path, wav_np, 48000)
        print(
            f"[WAV] {label}: duration={len(wav_np) / 48000:.3f}s, "
            f"rms={float(np.sqrt(np.mean(wav_np ** 2))):.6f}, "
            f"peak={float(np.max(np.abs(wav_np))):.6f}"
        )


if __name__ == "__main__":
    main()
