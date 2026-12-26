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
from IMSToucan.InferenceInterfaces.InferenceArchitectures.InferenceFastSpeech2 import FastSpeech2
from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DIAG_DIR = ROOT / "results" / "compat62_ablation"
PHONEMES = "jɛs."
ORIG_FS = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
COMPAT_FS = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.62compat.pt"


def summarize_mel(name, mel):
    mel = mel.detach().cpu().float()
    print(
        f"[MEL] {name}: shape={tuple(mel.shape)}, mean={mel.mean():.6f}, "
        f"std={mel.std():.6f}, min={mel.min():.6f}, max={mel.max():.6f}, "
        f"zero_ratio={(mel == 0).float().mean():.6f}"
    )


def save_wav(mel, model, label):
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
        f"peak={peak:.6f}, path={out_path.relative_to(ROOT)}"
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
    original_model = tts.model

    ckpt = torch.load(ORIG_FS, map_location="cpu")
    compat_state = {key: value.clone() for key, value in ckpt["model"].items()}
    old_weight = compat_state["encoder.embed.0.weight"]
    compat_state["encoder.embed.0.weight"] = old_weight[:, :62].contiguous()
    torch.save({"model": compat_state, "default_emb": ckpt["default_emb"]}, COMPAT_FS)

    compat_model = FastSpeech2(
        weights=compat_state,
        idim=62,
        utt_embed_dim=704,
    ).to(DEVICE)
    compat_model.eval()

    frontend = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)
    phones = frontend.string_to_tensor(PHONEMES, input_phonemes=True).to(DEVICE)
    active = [int(i) for i in torch.where(phones[0] != 0)[0].unique()]
    print(f"[PHONES] phonemes={PHONEMES!r}, shape={tuple(phones.shape)}, active={active}")

    emb = original_model.default_utterance_embedding

    for label, fsmodel in [("original66", original_model.phone2mel), ("compat62", compat_model)]:
        mel, durations, pitch, energy = fsmodel(
            phones,
            return_duration_pitch_energy=True,
            utterance_embedding=emb,
        )
        print(
            f"[DURATION] {label}: total={float(durations.sum()):.1f}, "
            f"values={durations.tolist()}"
        )
        summarize_mel(label, mel)
        save_wav(mel, original_model, label)

    print(f"[CKPT] compat checkpoint saved: {COMPAT_FS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
