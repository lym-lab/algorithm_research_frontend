from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
PHRASE = "The quick brown fox jumps over the lazy dog."

ckpt = torch.load(CKPT, map_location="cpu")
embed_weight = ckpt["model"]["encoder.embed.0.weight"].float()

print(f"[EMBED_WEIGHT] shape={tuple(embed_weight.shape)}")
col_std = embed_weight.std(dim=0)
col_mean_abs = embed_weight.abs().mean(dim=0)
print(f"[COL] first62 std mean={col_std[:62].mean():.6f}, max={col_std[:62].max():.6f}")
print(f"[COL] last4  std mean={col_std[62:].mean():.6f}, max={col_std[62:].max():.6f}")
for i in range(62, 66):
    print(f"[COL] dim{i}: std={col_std[i].item():.6f}, mean_abs={col_mean_abs[i].item():.6f}")

from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend

frontend = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)
phones = frontend.string_to_tensor(PHRASE, input_phonemes=False)
print(f"[TEXT] phone_count={len(phones)}, feature_dim={phones.shape[-1]}")
nonzero_dims = (phones != 0).any(dim=0)
print(f"[TEXT] nonzero_dims={int(nonzero_dims.sum().item())}")
for i in range(phones.shape[-1], 66):
    print(f"[TEXT] padded_dim={i}: all-zero")
