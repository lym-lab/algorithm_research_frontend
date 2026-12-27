from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "models" / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"

GROUPS = {
    "stress": [0],
    "tone": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "length": [10, 11, 12],
    "category": [13, 14, 15],
    "non_speech": [16, 17, 18, 19, 20, 21],
    "place": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
    "tongue": [36, 37, 38, 39, 40],
    "openness": [41, 42, 43, 44, 45, 46, 47],
    "roundedness": [48, 49],
    "manner": [50, 51, 52, 53, 54, 55, 56, 57, 58, 59],
    "voicing": [60, 61],
}


def group_of(col):
    for name, cols in GROUPS.items():
        if col in cols:
            return name
    return "missing"


def load_embed_weight():
    checkpoint = torch.load(CKPT, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)
    key = "encoder.embed.0.weight"
    if key not in state_dict:
        raise KeyError(f"{key} not found in checkpoint")
    return state_dict[key].detach().float()


def cosine_matrix(weight):
    normalized = torch.nn.functional.normalize(weight, dim=0)
    return normalized.T @ normalized


def print_nearest_columns(cosine, missing_cols):
    print("[NEAREST] missing columns vs existing columns:")
    for col in missing_cols:
        scores = cosine[col].clone()
        scores[col] = -2.0
        top = torch.topk(scores, k=min(8, scores.numel()))
        details = []
        for score, neighbor in zip(top.values.tolist(), top.indices.tolist()):
            details.append(f"{neighbor:02d}:{group_of(neighbor)}={score:.4f}")
        print(f"  col{col:02d}: " + ", ".join(details))


def print_group_alignment(weight, missing_cols):
    print("[GROUP] cosine to current feature-group mean:")
    group_means = {}
    for name, cols in GROUPS.items():
        group_means[name] = torch.nn.functional.normalize(weight[:, cols].mean(dim=1), dim=0)

    for col in missing_cols:
        vector = torch.nn.functional.normalize(weight[:, col], dim=0)
        scores = {
            name: torch.dot(vector, mean).item()
            for name, mean in group_means.items()
        }
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        details = ", ".join(f"{name}={score:.4f}" for name, score in ordered)
        print(f"  col{col:02d}: {details}")


def print_phoneme_patterns():
    from IMSToucan.Preprocessing.articulatory_features import generate_feature_table

    table = generate_feature_table()
    print("[PHONEME] current frontend active dimensions by group:")
    for symbol, vector in list(table.items())[:20]:
        active = [idx for idx, value in enumerate(vector) if value != 0]
        groups = sorted({group_of(idx) for idx in active})
        print(f"  {symbol}: active={active}, groups={groups}")


def main():
    weight = load_embed_weight()
    if weight.shape[1] != 66:
        print(f"[WARN] expected 66 input dims, got {weight.shape[1]}")

    cosine = cosine_matrix(weight)
    missing_cols = list(range(62, weight.shape[1]))

    print_nearest_columns(cosine, missing_cols)
    print_group_alignment(weight, missing_cols)
    print_phoneme_patterns()


if __name__ == "__main__":
    main()
