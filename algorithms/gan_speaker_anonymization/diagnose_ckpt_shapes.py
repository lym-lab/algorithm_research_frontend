from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"

ckpt = torch.load(CKPT, map_location="cpu")
print("[CKPT] top-level keys:", sorted(ckpt.keys()))
print("[CKPT] model keys:", len(ckpt["model"]))

default_emb = ckpt["default_emb"].float()
print(
    f"[CKPT] default_emb: shape={tuple(default_emb.shape)}, "
    f"norm={default_emb.norm().item():.6f}, mean={default_emb.mean().item():.6f}, "
    f"std={default_emb.std().item():.6f}"
)

keywords = ["embed", "embedding", "projection"]
for key, value in ckpt["model"].items():
    if any(k in key.lower() for k in keywords):
        arr = value.float()
        print(
            f"[SHAPE] {key}: shape={tuple(value.shape)}, "
            f"mean={arr.mean().item():.6f}, std={arr.std().item():.6f}"
        )
