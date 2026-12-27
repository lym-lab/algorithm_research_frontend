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
DIAG_DIR = ROOT / "results" / "input_text_ablation"

CASES = [
    ("yes_phonemes", "jɛs", True),
    ("yes_phonemes_period", "jɛs.", True),
    ("yes_phonemes_spaced", "j ɛ s", True),
    ("yes_grapheme", "yes", False),
    ("yes_grapheme_capital", "YES", False),
]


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
        f"peak={peak:.6f}, mel_shape={tuple(mel.shape)}"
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
    emb = model.default_utterance_embedding

    for label, text, is_phoneme in CASES:
        phones = model.text2phone.string_to_tensor(
            text,
            input_phonemes=is_phoneme,
        ).to(DEVICE)
        active = [int(i) for i in torch.where(phones[0] != 0)[0].unique()]
        mel, durations, pitch, energy = model.phone2mel(
            phones,
            return_duration_pitch_energy=True,
            utterance_embedding=emb,
        )
        print(
            f"[CASE] {label}: text={text!r}, phone_shape={tuple(phones.shape)}, "
            f"active={active}, durations={durations.tolist()}"
        )
        save_wav(model, mel, label)


if __name__ == "__main__":
    main()
