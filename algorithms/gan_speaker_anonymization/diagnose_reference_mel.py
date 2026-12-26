import os
import sys
from pathlib import Path

import numpy as np
import resampy
import soundfile as sf
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.tts import InferenceTTS
from IMSToucan.Preprocessing.AudioPreprocessor import AudioPreprocessor

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = ROOT / "results" / "diagnosis_reference_mel"
REF_WAV = ROOT / "data" / "api_uploads" / "api_ec5034e6" / "input.wav"


def mel_stats(name, mel):
    mel = mel.detach().cpu().float()
    print(
        f"[MEL] {name}: shape={tuple(mel.shape)}, mean={mel.mean():.4f}, "
        f"std={mel.std():.4f}, min={mel.min():.4f}, max={mel.max():.4f}"
    )


def wav_stats(name, wav_np):
    print(
        f"[WAV] {name}: duration={len(wav_np) / 48000:.3f}s, "
        f"rms={float(np.sqrt(np.mean(wav_np ** 2))):.6f}, "
        f"peak={float(np.max(np.abs(wav_np))):.6f}"
    )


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
    mel2wav = tts.model.mel2wav

    wav, sr = sf.read(REF_WAV)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = resampy.resample(wav, sr, 16000)
        sr = 16000

    preprocessor = AudioPreprocessor(input_sr=sr, output_sr=16000, cut_silence=False, device=DEVICE)
    ref_mel = preprocessor.audio_to_mel_spec_tensor(wav, normalize=True).to(DEVICE)
    mel_stats("reference_mel", ref_mel)

    wav_from_ref = mel2wav(ref_mel, normalize_before=False)
    wav_np = wav_from_ref.detach().cpu().numpy()
    out_path = OUT_DIR / "reference_mel_to_wav.wav"
    sf.write(out_path, wav_np, 48000)
    wav_stats("reference_mel_to_wav", wav_np)

    sf.write(OUT_DIR / "reference_input_16k.wav", wav, 16000)
    print("[SAVED] directory:", OUT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
