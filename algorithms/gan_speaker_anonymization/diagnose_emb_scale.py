import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.tts import InferenceTTS

TASK_ID = "ec5034e6"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = ROOT / "results" / "diagnosis_scale"
PHRASE = "The quick brown fox jumps over the lazy dog."
ECAPA_DIM = 192


def stats(name, vec):
    vec = vec.detach().cpu().float()
    print(
        f"[STAT] {name}: shape={tuple(vec.shape)}, norm={vec.norm().item():.4f}, "
        f"mean={vec.mean().item():.6f}, std={vec.std().item():.6f}, "
        f"min={vec.min().item():.6f}, max={vec.max().item():.6f}"
    )


def l2_scale(v, target_norm):
    return F.normalize(v.float(), dim=0) * target_norm


def zscore_scale(v, target):
    v = v.float() - v.float().mean()
    v = v / v.float().std()
    return v * target.float().std() + target.float().mean()


def half_l2_scale(v, target_norm):
    first = F.normalize(v[:ECAPA_DIM].float(), dim=0)
    second = F.normalize(v[ECAPA_DIM:].float(), dim=0)
    out = torch.cat([first, second], dim=0)
    return F.normalize(out, dim=0) * target_norm


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gan_ckpt = torch.load(
        ROOT / "models" / "anonymization" / "gan" / "gan.pt",
        map_location="cpu"
    )
    gan_mean = gan_ckpt["mean"]
    gan_std = gan_ckpt["std"]
    print("[GAN CKPT] mean shape:", tuple(gan_mean.shape), "std shape:", tuple(gan_std.shape))
    stats("gan_mean", gan_mean)
    stats("gan_std", gan_std)

    pool_path = ROOT / "models" / "anonymization" / "gan" / "wgan_generated_vectors.pt"
    if pool_path.exists():
        pool = torch.load(pool_path, map_location="cpu")
        print("[POOL] shape:", tuple(pool.shape))
        stats("pool_all", pool[0])
        stats("pool_ecapa", pool[0, :ECAPA_DIM])
        stats("pool_xvector", pool[0, ECAPA_DIM:])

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

    default_emb = model.default_utterance_embedding.detach().cpu()
    anon_emb = torch.load(
        ROOT / "results" / "speaker_embeddings" / "gan" / f"api_{TASK_ID}" / "speaker_vectors.pt",
        map_location="cpu"
    )[0].detach().cpu()

    original_files = list((ROOT / "original_speaker_embeddings" / f"api_{TASK_ID}").glob("*/speaker_vectors.pt"))
    original_emb = None
    if original_files:
        original_emb = torch.load(original_files[0], map_location="cpu")[0].detach().cpu()

    stats("default", default_emb)
    stats("anon_raw", anon_emb)
    if original_emb is not None:
        stats("original_raw", original_emb)

    variants = {
        "l2": lambda v: l2_scale(v, default_emb.norm().item()),
        "zscore": lambda v: zscore_scale(v, default_emb),
        "half_l2": lambda v: half_l2_scale(v, default_emb.norm().item()),
    }

    def synthesize(emb, label):
        model.default_utterance_embedding = emb.to(DEVICE)
        wav = model(text=PHRASE, text_is_phonemes=False)
        wav_np = wav.detach().cpu().numpy()
        out_path = OUT_DIR / f"{label}.wav"
        sf.write(out_path, wav_np, 48000)
        print(
            f"[WAV] {label}: duration={len(wav_np) / 48000:.3f}s, "
            f"rms={float(np.sqrt(np.mean(wav_np ** 2))):.6f}, "
            f"peak={float(np.max(np.abs(wav_np))):.6f}"
        )

    synthesize(default_emb, "default_phrase")
    for variant_name, transform in variants.items():
        synthesize(transform(anon_emb), f"anon_{variant_name}")
        if original_emb is not None:
            synthesize(transform(original_emb), f"original_{variant_name}")


if __name__ == "__main__":
    main()
