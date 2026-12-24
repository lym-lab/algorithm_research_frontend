from pathlib import Path
import os
import sys

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.tts import InferenceTTS

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DIAG_DIR = ROOT / "results" / "speaker_condition_ablation"
PHONEMES = "jɛs"


def make_variants(default_emb):
    unit = default_emb / (default_emb.norm() + 1e-8)
    return {
        "zero": torch.zeros_like(default_emb),
        "scale_0.1": default_emb * 0.1,
        "scale_0.3": default_emb * 0.3,
        "scale_0.5": default_emb * 0.5,
        "default": default_emb,
        "scale_2.0": default_emb * 2.0,
        "unit_norm": unit,
    }


def main():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=ROOT / "models",
        results_dir=DIAG_DIR,
        device=DEVICE,
        data_dir=ROOT / "data" / "diagnosis",
        output_sr=48000,
    )
    model = tts.model
    phones = model.text2phone.string_to_tensor(PHONEMES, input_phonemes=True).to(DEVICE)
    default_emb = model.default_utterance_embedding.detach().cpu()

    for label, emb in make_variants(default_emb).items():
        emb = emb.to(DEVICE)
        mel, durations, pitch, energy = model.phone2mel(
            phones,
            return_duration_pitch_energy=True,
            utterance_embedding=emb,
        )
        mel_t = mel.transpose(0, 1)
        wave = model.mel2wav(mel_t)
        wave_np = wave.detach().cpu().numpy()
        out_path = DIAG_DIR / f"{label}.wav"
        sf.write(out_path, wave_np, 48000)
        rms = float(np.sqrt(np.mean(wave_np ** 2)))
        peak = float(np.max(np.abs(wave_np)))
        duration = len(wave_np) / 48000
        print(
            f"[COND] {label}: emb_norm={emb.norm():.4f}, durations={durations.tolist()}, "
            f"mel={tuple(mel.shape)}, duration={duration:.3f}s, rms={rms:.6f}, peak={peak:.6f}"
        )


if __name__ == "__main__":
    main()
