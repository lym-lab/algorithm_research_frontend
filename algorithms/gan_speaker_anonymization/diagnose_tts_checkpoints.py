from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
TTS_DIR = ROOT / "models" / "tts"

for ckpt_path in sorted(TTS_DIR.rglob("*.pt")):
    print(f"\n[FILE] {ckpt_path.relative_to(ROOT)}")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict):
            print("  not a state-dict checkpoint")
            continue
        print("  top-level keys:", sorted(ckpt.keys())[:10])
        model = ckpt.get("model", ckpt)
        if not isinstance(model, dict):
            continue
        print("  model keys:", len(model))
        default_emb = ckpt.get("default_emb")
        if default_emb is not None:
            print(f"  default_emb shape={tuple(default_emb.shape)}")
        for key in ["encoder.embed.0.weight", "encoder.embedding_projection.0.weight", "encoder.hs_emb_projection.weight"]:
            if key in model:
                print(f"  {key}: {tuple(model[key].shape)}")
    except Exception as exc:
        print(f"  load error: {type(exc).__name__}: {exc}")
