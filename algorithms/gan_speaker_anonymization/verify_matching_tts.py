import json
import sys
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from IMSToucan.Preprocessing.ArticulatoryCombinedTextFrontend import ArticulatoryCombinedTextFrontend
from IMSToucan.InferenceInterfaces.AnonFastSpeech2 import AnonFastSpeech2


def audio_stats(wav: np.ndarray):
    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak = float(np.max(np.abs(wav)))
    return {
        "samples": int(wav.shape[0]),
        "rms": rms,
        "peak": peak,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = ROOT / "models"
    fastspeech_path = model_dir / "tts" / "FastSpeech2_Multi" / "trained_on_ground_truth_phonemes.pt"
    hifigan_path = model_dir / "tts" / "HiFiGAN_combined" / "best.pt"

    print("[FRONTEND] build matching frontend")
    frontend = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)

    test_phones = "jɛs."
    phones_tensor = frontend.string_to_tensor(test_phones, input_phonemes=True)
    print(f"[FRONTEND] phones={test_phones}")
    print(f"[FRONTEND] tensor shape={tuple(phones_tensor.shape)}")
    print(f"[FRONTEND] nonzero dims={int((phones_tensor.std(dim=0) > 0).sum())}")
    print(f"[FRONTEND] feature mean={float(phones_tensor.mean()):.6f} std={float(phones_tensor.std()):.6f}")

    if phones_tensor.shape[-1] != 66:
        raise RuntimeError(f"Expected 66 input features, got {phones_tensor.shape[-1]}")

    print("[CHECKPOINT] inspect FastSpeech2 keys")
    ckpt = torch.load(fastspeech_path, map_location="cpu")
    model_state = ckpt["model"]
    lang_keys = [k for k in model_state.keys() if "language" in k or "lang_" in k]
    print(f"[CHECKPOINT] language-related keys={lang_keys}")
    print(f"[CHECKPOINT] default_emb shape={tuple(ckpt['default_emb'].shape)}")

    print("[TTS] load matching AnonFastSpeech2")
    tts = AnonFastSpeech2(
        path_to_hifigan_model=hifigan_path,
        path_to_fastspeech_model=fastspeech_path,
        device=device,
        language="en"
    )

    print("[TTS] synthesize short phoneme sample")
    tts.default_utterance_embedding = ckpt["default_emb"].to(device)
    wav = tts(text=test_phones, text_is_phonemes=True)
    wav_np = wav.detach().cpu().numpy()
    stats = audio_stats(wav_np)
    stats["duration_48k_s"] = stats["samples"] / 48000

    out_dir = ROOT / "results" / "diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "matching_frontend_jess.wav"
    import soundfile as sf
    sf.write(out_wav, wav_np, 48000)

    result = {
        "frontend_shape": list(phones_tensor.shape),
        "lang_keys": lang_keys,
        "audio": stats,
        "output_wav": str(out_wav),
    }
    print("[RESULT] " + json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
