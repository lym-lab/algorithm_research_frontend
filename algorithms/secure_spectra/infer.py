"""Minimal SecureSpectra LibriSpeech inference on a local audio file."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "SecureSpectra-main" / "libri_experiments"
sys.path.insert(0, str(REPO))
import models

# The released implementation hardcodes CUDA and supplies a 32-bit
# alternating default message, while the checkpoint expects 32 additional
# channels. Use that fixed alternating 32-bit message explicitly for this
# compatibility experiment.
def replicate_on_device(unet_feature_map):
    features = unet_feature_map
    n, _, h, w = features.shape
    message = torch.tensor([1, 0] * 16, dtype=features.dtype, device=features.device)
    return torch.cat([features, message.view(1, 32, 1, 1).expand(n, -1, h, w)], dim=1)

models.replicate_and_concat = replicate_on_device

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    np.random.seed(0)
    torch.set_num_threads(2)
    sr = 24000
    audio, _ = librosa.load(args.audio, sr=sr, mono=True)
    length = round(5.44 * sr)
    audio = librosa.util.fix_length(audio[:length], size=length)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128), ref=np.max)
    lo, hi = float(mel.min()), float(mel.max())
    if hi <= lo:
        raise ValueError("Silent or constant spectrogram")
    x = torch.from_numpy(((mel - lo) / (hi - lo)).astype(np.float32))[None, None]
    signer, verifier = models.SignatureNet(), models.VerifierNet()
    for model, filename in [(signer, "best_model_sign_libri.pt"), (verifier, "best_model_verify_libri.pt")]:
        model.load_state_dict(torch.load(REPO / filename, map_location="cpu", weights_only=True))
        model.eval()
    with torch.inference_mode():
        signed = signer(x)
        original_score = verifier(x).item()
        signed_score = verifier(signed).item()
    args.output.mkdir(parents=True, exist_ok=True)
    signed_np = signed[0, 0].numpy()
    sf.write(args.output / "original.wav", audio, sr)
    signed_db = signed_np * (hi - lo) + lo
    reconstructed = librosa.feature.inverse.mel_to_audio(librosa.db_to_power(signed_db), sr=sr, n_fft=2048, hop_length=512, n_iter=32)
    sf.write(args.output / "signed.wav", reconstructed, sr)
    np.savez(args.output / "mel.npz", original=mel, signed=signed_np)
    recovered, _ = librosa.load(args.output / "signed.wav", sr=sr)
    recovered_mel = librosa.power_to_db(librosa.feature.melspectrogram(y=recovered, sr=sr, n_mels=128), ref=np.max)
    recovered_mel = (recovered_mel - recovered_mel.min()) / (recovered_mel.max() - recovered_mel.min())
    with torch.inference_mode():
        wav_score = verifier(torch.from_numpy(recovered_mel.astype(np.float32))[None, None]).item()
    print(f"mel shape: {tuple(x.shape)}")
    print(f"original mel score: {original_score:.6f}")
    print(f"signed mel score:   {signed_score:.6f}")
    print(f"reconstructed WAV score: {wav_score:.6f}")
    print("Scores are signature-model outputs, not validated clone probabilities.")
    print(f"Outputs: {args.output.resolve()}")

if __name__ == "__main__":
    main()
