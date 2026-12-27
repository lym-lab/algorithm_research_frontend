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
DIAG_DIR = ROOT / "results" / "diagnosis_inference"
PHONEMES = "jɛs."


def tensor_stats(name, vec):
    vec = vec.detach().cpu().float()
    nonzero = vec[vec != 0]
    print(
        f"[{name}] shape={tuple(vec.shape)}, "
        f"mean={vec.mean():.6f}, std={vec.std():.6f}, "
        f"min={vec.min():.6f}, max={vec.max():.6f}, "
        f"zero_ratio={(vec == 0).float().mean():.6f}"
    )
    if nonzero.numel() > 0:
        print(
            f"  nonzero mean={nonzero.mean():.6f}, "
            f"nonzero std={nonzero.std():.6f}, "
            f"nonzero_count={nonzero.numel()}"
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
    active = [int(i) for i in torch.where(phones[0] != 0)[0].unique()]
    print(f"[PHONES] phonemes={PHONEMES!r}, shape={tuple(phones.shape)}, active={active}")

    mel, durations, pitch, energy = model.phone2mel(
        phones,
        return_duration_pitch_energy=True,
        utterance_embedding=model.default_utterance_embedding,
    )

    print(f"[DURATION] total_frames={float(durations.sum()):.4f}, values={durations.tolist()}")
    tensor_stats("PITCH", pitch)
    tensor_stats("ENERGY", energy)
    tensor_stats("MEL", mel)

    mel_t = mel.transpose(0, 1)
    wave = model.mel2wav(mel_t)
    wave_np = wave.detach().cpu().numpy()
    out_path = DIAG_DIR / "phoneme_debug.wav"
    sf.write(out_path, wave_np, 48000)

    rms = float(np.sqrt(np.mean(wave_np ** 2)))
    peak = float(np.max(np.abs(wave_np)))
    duration = len(wave_np) / 48000
    print(
        f"[WAV] duration={duration:.3f}s, rms={rms:.6f}, "
        f"peak={peak:.6f}, path={out_path.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
