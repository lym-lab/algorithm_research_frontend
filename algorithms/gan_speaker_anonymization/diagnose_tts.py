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


TASK_ID = "ec5034e6"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DIAG_DIR = ROOT / "results" / "diagnosis"


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(
        a.unsqueeze(0).cpu(),
        b.unsqueeze(0).cpu()
    ).item()


def vec_stats(name, vec):
    vec = vec.detach().cpu().float()
    print(
        f"[EMB] {name}: shape={tuple(vec.shape)}, "
        f"norm={vec.norm().item():.4f}, mean={vec.mean().item():.6f}, "
        f"std={vec.std().item():.6f}, min={vec.min().item():.6f}, max={vec.max().item():.6f}"
    )


def main():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    fs_path = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
    ckpt = torch.load(fs_path, map_location="cpu")
    print("[CKPT] keys:", list(ckpt.keys()))
    print("[CKPT] default_emb shape:", tuple(ckpt["default_emb"].shape))
    for key, value in ckpt["model"].items():
        if "embedding_projection" in key or "hs_emb_projection" in key:
            print(f"[CKPT] {key}: shape={tuple(value.shape)}")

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

    default_emb = model.default_utterance_embedding.detach().cpu()
    anon_path = ROOT / "results" / "speaker_embeddings" / "gan" / f"api_{TASK_ID}" / "speaker_vectors.pt"
    anon_emb = torch.load(anon_path, map_location="cpu")[0].detach().cpu()

    original_files = list((ROOT / "original_speaker_embeddings" / f"api_{TASK_ID}").glob("*/speaker_vectors.pt"))
    original_emb = None
    if original_files:
        original_emb = torch.load(original_files[0], map_location="cpu")[0].detach().cpu()

    vec_stats("default_checkpoint", default_emb)
    vec_stats("anon_gan", anon_emb)
    if original_emb is not None:
        vec_stats("original_source", original_emb)
        print(f"[SIM] original vs anon: {cosine(original_emb, anon_emb):.6f}")
    print(f"[SIM] default vs anon: {cosine(default_emb, anon_emb):.6f}")
    if original_emb is not None:
        print(f"[SIM] default vs original: {cosine(default_emb, original_emb):.6f}")

    def synthesize(emb, text, text_is_phonemes, label):
        model.default_utterance_embedding = emb.to(DEVICE)
        wav = model(text=text, text_is_phonemes=text_is_phonemes)
        wav_np = wav.detach().cpu().numpy()
        out_path = DIAG_DIR / f"{label}.wav"
        sf.write(out_path, wav_np, 48000)
        rms = float(np.sqrt(np.mean(wav_np ** 2)))
        peak = float(np.max(np.abs(wav_np)))
        duration = len(wav_np) / 48000
        print(
            f"[WAV] {label}: duration={duration:.3f}s, rms={rms:.6f}, "
            f"peak={peak:.6f}, path={out_path.relative_to(ROOT)}"
        )

    synthesize(default_emb, "jes.", True, "default_yes")
    synthesize(anon_emb, "jes.", True, "anon_yes")
    if original_emb is not None:
        synthesize(original_emb, "jes.", True, "original_yes")

    phrase = "The quick brown fox jumps over the lazy dog."
    synthesize(default_emb, phrase, False, "default_phrase")
    synthesize(anon_emb, phrase, False, "anon_phrase")


if __name__ == "__main__":
    main()
