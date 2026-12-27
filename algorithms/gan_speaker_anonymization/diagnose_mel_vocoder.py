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
OUT_DIR = ROOT / "results" / "diagnosis_vocoder"
PHRASE = "The quick brown fox jumps over the lazy dog."
HIFIGAN_PATH = ROOT / "models" / "tts" / "HiFiGAN_combined" / "best.pt"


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
    model = tts.model
    phone2mel = model.phone2mel
    mel2wav = model.mel2wav

    hif_ckpt = torch.load(HIFIGAN_PATH, map_location="cpu")
    print("[HIFIGAN] top-level keys:", sorted(hif_ckpt.keys()))
    generator_keys = list(hif_ckpt["generator"].keys())
    print("[HIFIGAN] generator keys:", len(generator_keys))
    stat_keys = [k for k in generator_keys if any(x in k.lower() for x in ["mean", "scale", "std", "var"])]
    print("[HIFIGAN] generator stat keys:", stat_keys)
    other_keys = [k for k in hif_ckpt.keys() if k != "generator"]
    print("[HIFIGAN] non-generator keys:", other_keys)

    emb = model.default_utterance_embedding.to(DEVICE)
    phones = model.text2phone.string_to_tensor(PHRASE, input_phonemes=False).to(DEVICE)
    ilens = torch.tensor([phones.shape[0]], dtype=torch.long, device=DEVICE)

    phone2mel.eval()
    before_outs, after_outs, durations, pitch, energy = phone2mel._forward(
        phones.unsqueeze(0),
        ilens,
        gold_durations=None,
        is_inference=True,
        gold_pitch=None,
        gold_energy=None,
        utterance_embedding=emb.unsqueeze(0),
        lang_ids=model.lang_id,
    )

    before_mel = before_outs[0]
    after_mel = after_outs[0]
    mel_stats("before_postnet", before_mel)
    mel_stats("after_postnet", after_mel)

    variants = {
        "vocoder_after_postnet": after_mel.transpose(0, 1),
        "vocoder_before_postnet": before_mel.transpose(0, 1),
    }

    for label, mel in variants.items():
        wav = mel2wav(mel, normalize_before=False)
        wav_np = wav.detach().cpu().numpy()
        sf.write(OUT_DIR / f"{label}.wav", wav_np, 48000)
        wav_stats(label, wav_np)

    print("[SAVED] directory:", OUT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
