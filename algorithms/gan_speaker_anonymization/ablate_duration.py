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
DIAG_DIR = ROOT / "results" / "duration_ablation"
PHONEMES = "jɛs."
FACTORS = [1.0, 2.0, 3.0, 4.0]
FORCED_DURATIONS = [20, 30, 40, 20]


def save_wav(model, mel, label):
    mel_t = mel.transpose(0, 1)
    wave = model.mel2wav(mel_t)
    wave_np = wave.detach().cpu().numpy()
    out_path = DIAG_DIR / f"{label}.wav"
    sf.write(out_path, wave_np, 48000)
    rms = float(np.sqrt(np.mean(wave_np ** 2)))
    peak = float(np.max(np.abs(wave_np)))
    duration = len(wave_np) / 48000
    print(
        f"[WAV] {label}: duration={duration:.3f}s, rms={rms:.6f}, "
        f"peak={peak:.6f}, mel_shape={tuple(mel.shape)}, path={out_path.relative_to(ROOT)}"
    )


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
    emb = model.default_utterance_embedding

    for factor in FACTORS:
        mel, durations, pitch, energy = model.phone2mel(
            phones,
            return_duration_pitch_energy=True,
            utterance_embedding=emb,
            duration_scaling_factor=factor,
        )
        print(
            f"[DURATION] factor={factor}: total={float(durations.sum()):.1f}, "
            f"values={durations.tolist()}"
        )
        save_wav(model, mel, f"factor_{factor:.1f}")

    forced = torch.tensor(FORCED_DURATIONS, dtype=torch.long, device=DEVICE)
    mel, durations, pitch, energy = model.phone2mel(
        phones,
        return_duration_pitch_energy=True,
        utterance_embedding=emb,
        durations=forced,
    )
    print(f"[DURATION] forced: total={float(durations.sum()):.1f}, values={durations.tolist()}")
    save_wav(model, mel, "forced_duration")


if __name__ == "__main__":
    main()
