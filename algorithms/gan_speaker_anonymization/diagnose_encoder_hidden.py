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

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DIAG_DIR = ROOT / "results" / "encoder_hidden"
PHONEMES = "jɛs"


def save_wav(mel, model, label):
    mel_t = mel.transpose(0, 1)
    wave = model.mel2wav(mel_t)
    wave_np = wave.detach().cpu().numpy()
    out_path = DIAG_DIR / f"{label}.wav"
    sf.write(out_path, wave_np, 48000)
    rms = float(np.sqrt(np.mean(wave_np ** 2)))
    peak = float(np.max(np.abs(wave_np)))
    print(f"[WAV] {label}: duration={len(wave_np)/48000:.3f}s, rms={rms:.6f}, peak={peak:.6f}")


def hidden_stats(label, hidden):
    h = hidden[0].detach().cpu().float()
    print(f"\n[HIDDEN] {label}: shape={tuple(h.shape)}")
    for i, row in enumerate(h):
        print(
            f"  phone {i}: norm={row.norm():.4f}, mean={row.mean():.6f}, "
            f"std={row.std():.6f}, min={row.min():.6f}, max={row.max():.6f}"
        )
    sim = torch.nn.functional.cosine_similarity(h.unsqueeze(1), h.unsqueeze(0), dim=-1)
    print("  pairwise cosine:")
    for row in sim:
        print("   ", " ".join(f"{x:.4f}" for x in row))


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
    model = tts.model
    fs = model.phone2mel

    phones = model.text2phone.string_to_tensor(PHONEMES, input_phonemes=True).to(DEVICE)
    ilens = torch.tensor([phones.shape[0]], dtype=torch.long, device=DEVICE)
    masks = fs._source_mask(ilens)

    if phones.size(-1) != fs.idim:
        pad = torch.zeros(1, phones.shape[0], fs.idim - phones.size(-1), device=DEVICE)
        phones_padded = torch.cat([phones.unsqueeze(0), pad], dim=-1)
    else:
        phones_padded = phones.unsqueeze(0)

    emb = model.default_utterance_embedding

    hidden_with_emb, _ = fs.encoder(phones_padded, masks, utterance_embedding=emb.unsqueeze(0))
    hidden_no_emb, _ = fs.encoder(phones_padded, masks, utterance_embedding=None)
    hidden_stats("with_emb", hidden_with_emb)
    hidden_stats("no_emb", hidden_no_emb)

    before, after, durations, pitch, energy = fs._forward(
        phones_padded,
        ilens,
        gold_durations=None,
        is_inference=True,
        utterance_embedding=emb.unsqueeze(0),
    )
    print(f"\n[OUT] durations={durations.tolist()}, pitch={pitch.tolist()}, energy={energy.tolist()}")
    print(f"[MEL] before shape={tuple(before[0].shape)}, after shape={tuple(after[0].shape)}")
    save_wav(before[0], model, "before_postnet")
    save_wav(after[0], model, "after_postnet")


if __name__ == "__main__":
    main()
