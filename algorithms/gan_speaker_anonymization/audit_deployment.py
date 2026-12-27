from pathlib import Path
import json
import zipfile

import torch

ROOT = Path(__file__).resolve().parent

EXPECTED = [
    "models/anonymization/gan/gan.pt",
    "models/anonymization/gan/settings.json",
    "models/asr/asr_improved_tts-phn_en.zip",
    "models/tts/FastSpeech2_Multi/trained_on_ground_truth_phonemes.pt",
    "models/tts/HiFiGAN_combined/best.pt",
]


def bytes_fmt(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def main():
    print("[DEPLOYMENT] file inventory")
    missing = []
    for rel in EXPECTED:
        path = ROOT / rel
        if path.exists():
            print(f"  OK  {rel} ({bytes_fmt(path.stat().st_size)})")
        else:
            missing.append(rel)
            print(f"  MISSING  {rel}")

    if missing:
        print(f"\n[RESULT] missing_files={len(missing)}")
        return

    gan_path = ROOT / EXPECTED[0]
    gan = torch.load(gan_path, map_location="cpu")
    print(f"\n[GAN] top-level keys={list(gan.keys())[:10]}")
    if "pool_embeddings" in gan:
        print(f"[GAN] pool_embeddings shape={tuple(gan['pool_embeddings'].shape)}")
    elif "speaker_vectors" in gan:
        print(f"[GAN] speaker_vectors shape={tuple(gan['speaker_vectors'].shape)}")

    settings_path = ROOT / EXPECTED[1]
    try:
        settings = json.loads(settings_path.read_text(encoding="utf8"))
        print(f"[GAN] settings keys={list(settings.keys())}")
    except Exception as exc:
        print(f"[GAN] settings read failed: {exc!r}")

    asr_zip = ROOT / EXPECTED[2]
    with zipfile.ZipFile(asr_zip) as zf:
        names = zf.namelist()
        print(f"\n[ASR] zip_entries={len(names)}")
        for name in names[:20]:
            print(f"  {name}")

    fs_path = ROOT / EXPECTED[3]
    fs = torch.load(fs_path, map_location="cpu")
    fs_state = fs.get("model", fs)
    print(f"\n[FASTSPEECH] top-level keys={list(fs.keys())}")
    print(f"[FASTSPEECH] state_tensors={len(fs_state)}")
    for key in [
        "encoder.embed.0.weight",
        "encoder.embedding_projection.0.weight",
        "encoder.hs_emb_projection.weight",
    ]:
        if key in fs_state:
            print(f"[FASTSPEECH] {key}={tuple(fs_state[key].shape)}")
    if "default_emb" in fs:
        print(f"[FASTSPEECH] default_emb={tuple(fs['default_emb'].shape)}")

    hifi_path = ROOT / EXPECTED[4]
    hifi = torch.load(hifi_path, map_location="cpu")
    hifi_state = hifi.get("generator", hifi)
    print(f"\n[HIFIGAN] top-level keys={list(hifi.keys())}")
    print(f"[HIFIGAN] state_tensors={len(hifi_state)}")

    print("\n[RESULT] deployment inventory check completed")


if __name__ == "__main__":
    main()
