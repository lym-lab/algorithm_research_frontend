from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
SAMPLE_PHONEMES = [
    "jɛs.",
    "hɛlo wɜld.",
    "ðə kwɪk bɹaʊn fɑks dʒʌmps oʊvɜ ðə leɪzi dɑɡ.",
]


def summarize_tensor(name, tensor):
    if not isinstance(tensor, torch.Tensor):
        print(f"[{name}] type={type(tensor).__name__}")
        return

    print(f"[{name}] shape={tuple(tensor.shape)}, dtype={tensor.dtype}")
    if tensor.dim() == 0:
        print(f"  value={tensor.item()}")
        return

    flat = tensor.detach().float().reshape(-1)
    print(
        f"  mean={flat.mean():.6f}, "
        f"std={flat.std():.6f}, "
        f"min={flat.min():.6f}, "
        f"max={flat.max():.6f}, "
        f"norm={flat.norm():.6f}"
    )


def print_top_level_keys(checkpoint):
    print("[CHECKPOINT] top-level keys:")
    for key, value in checkpoint.items():
        summarize_tensor(key, value)


def search_metadata_keys(checkpoint, prefix=""):
    meta_names = ("config", "version", "meta", "frontend", "idim", "hparams")
    for key, value in checkpoint.items():
        full_key = f"{prefix}.{key}" if prefix else key
        lowered = key.lower()
        if any(name in lowered for name in meta_names):
            summarize_tensor(full_key, value)
        if isinstance(value, dict):
            search_metadata_keys(value, full_key)


def print_state_dict_shapes(state_dict):
    print("[STATE_DICT] shape summary:")
    for key, tensor in sorted(state_dict.items()):
        if isinstance(tensor, torch.Tensor):
            print(f"  {key}: {tuple(tensor.shape)}")
        else:
            print(f"  {key}: {type(tensor).__name__}")


def analyze_embed_weight(state_dict):
    weight_key = "encoder.embed.0.weight"
    if weight_key not in state_dict:
        print(f"[EMBED] missing {weight_key}")
        return None

    weight = state_dict[weight_key].detach().float()
    cols = weight.shape[1]
    print(f"[EMBED] input_dim={cols}")

    col_std = weight.std(dim=0)
    col_norm = weight.norm(dim=0)
    col_mean_abs = weight.abs().mean(dim=0)

    for i in range(cols):
        print(
            f"  col{i:02d}: "
            f"std={col_std[i]:.6f}, "
            f"norm={col_norm[i]:.6f}, "
            f"mean_abs={col_mean_abs[i]:.6f}"
        )

    if cols == 66:
        print(f"[EMBED] current_frontend_dim=62, missing_cols={list(range(62, 66))}")
        print(
            "[EMBED] last4 std mean="
            f"{col_std[62:].mean():.6f}, "
            f"last4 norm mean={col_norm[62:].mean():.6f}"
        )

    return weight


def analyze_frontend_vectors():
    from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend

    frontend = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)

    for phonemes in SAMPLE_PHONEMES:
        vector = frontend.string_to_tensor(phonemes, input_phonemes=True)
        active = [int(i) for i in torch.where(vector != 0)[1].unique()]
        print(
            f"[FRONTEND] phonemes={phonemes!r}, "
            f"phones={len(vector)}, feature_dim={vector.shape[-1]}, active_dims={active}"
        )


def main():
    if not CKPT.exists():
        raise FileNotFoundError(f"checkpoint not found: {CKPT}")

    checkpoint = torch.load(CKPT, map_location="cpu")
    print_top_level_keys(checkpoint)
    search_metadata_keys(checkpoint)

    state_dict = checkpoint.get("model", checkpoint)
    print_state_dict_shapes(state_dict)
    analyze_embed_weight(state_dict)
    analyze_frontend_vectors()


if __name__ == "__main__":
    main()
