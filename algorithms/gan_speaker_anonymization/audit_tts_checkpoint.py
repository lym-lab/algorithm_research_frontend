from pathlib import Path
import os
import sys
from collections import defaultdict

import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.tts import InferenceTTS

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
FS_PATH = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
HIFIGAN_PATH = ROOT / "models" / "tts" / "HiFiGAN_combined" / "best.pt"


def shape(tensor):
    return tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__


def compare_state_dicts(ckpt_state, model_state, label):
    ckpt_keys = set(ckpt_state.keys())
    model_keys = set(model_state.keys())

    missing = sorted(ckpt_keys - model_keys)
    unexpected = sorted(model_keys - ckpt_keys)
    common = sorted(ckpt_keys & model_keys)

    print(f"\n[{label}] keys: checkpoint={len(ckpt_keys)}, model={len(model_keys)}, common={len(common)}")
    print(f"[{label}] missing_in_model={len(missing)}")
    for key in missing:
        print(f"  MISSING {key}: {shape(ckpt_state[key])}")

    print(f"[{label}] unexpected_in_model={len(unexpected)}")
    for key in unexpected:
        print(f"  UNEXPECTED {key}: {shape(model_state[key])}")

    mismatches = []
    for key in common:
        if isinstance(ckpt_state[key], torch.Tensor) and isinstance(model_state[key], torch.Tensor):
            if ckpt_state[key].shape != model_state[key].shape:
                mismatches.append((key, tuple(ckpt_state[key].shape), tuple(model_state[key].shape)))

    print(f"[{label}] shape_mismatches={len(mismatches)}")
    for key, ckpt_shape, model_shape in mismatches:
        print(f"  MISMATCH {key}: checkpoint={ckpt_shape}, model={model_shape}")

    return {"missing": missing, "unexpected": unexpected, "mismatches": mismatches}


def print_grouped_shapes(state_dict, label):
    groups = defaultdict(list)
    for key, tensor in sorted(state_dict.items()):
        group = key.split(".")[0]
        groups[group].append((key, shape(tensor)))

    print(f"\n[{label}] grouped checkpoint shapes:")
    for group, entries in sorted(groups.items()):
        print(f"  {group}: {len(entries)} tensors")
        for key, shp in entries:
            print(f"    {key}: {shp}")


def main():
    if not FS_PATH.exists():
        raise FileNotFoundError(FS_PATH)
    if not HIFIGAN_PATH.exists():
        raise FileNotFoundError(HIFIGAN_PATH)

    fs_ckpt = torch.load(FS_PATH, map_location="cpu")
    print("[FS] top-level keys:", list(fs_ckpt.keys()))

    if "default_emb" in fs_ckpt:
        emb = fs_ckpt["default_emb"].detach().float()
        print(
            f"[FS] default_emb: shape={tuple(emb.shape)}, norm={emb.norm():.6f}, "
            f"mean={emb.mean():.6f}, std={emb.std():.6f}, min={emb.min():.6f}, max={emb.max():.6f}"
        )

    fs_state = fs_ckpt.get("model", fs_ckpt)
    print_grouped_shapes(fs_state, "FastSpeech2")

    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=ROOT / "models",
        results_dir=ROOT / "results" / "audit_tts",
        device=DEVICE,
        data_dir=ROOT / "data" / "diagnosis",
        output_sr=48000,
    )
    model_state = tts.model.phone2mel.state_dict()
    compare_state_dicts(fs_state, model_state, "FastSpeech2")

    weight = fs_state.get("encoder.embed.0.weight")
    if isinstance(weight, torch.Tensor):
        print(f"\n[AUDIT] encoder.embed.0.weight shape={tuple(weight.shape)} -> expected input_dim={weight.shape[1]}")

    proj = fs_state.get("encoder.embedding_projection.0.weight")
    if isinstance(proj, torch.Tensor):
        print(f"[AUDIT] embedding_projection.0.weight shape={tuple(proj.shape)} -> expected speaker_dim={proj.shape[1]}, projected_dim={proj.shape[0]}")

    hs_proj = fs_state.get("encoder.hs_emb_projection.weight")
    if isinstance(hs_proj, torch.Tensor):
        print(f"[AUDIT] hs_emb_projection.weight shape={tuple(hs_proj.shape)} -> expected concat_dim={hs_proj.shape[1]}")

    hifi_ckpt = torch.load(HIFIGAN_PATH, map_location="cpu")
    print("\n[HIFIGAN] top-level keys:", list(hifi_ckpt.keys()))
    hifi_state = hifi_ckpt.get("generator", hifi_ckpt)
    print(f"[HIFIGAN] generator tensors={len(hifi_state)}")

    from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend
    frontend = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)
    vector = frontend.string_to_tensor("jɛs", input_phonemes=True)
    print(f"\n[AUDIT] frontend feature_dim={vector.shape[-1]}, sample_phones={vector.shape[0]}")


if __name__ == "__main__":
    main()
