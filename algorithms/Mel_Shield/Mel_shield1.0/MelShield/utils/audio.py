from __future__ import annotations
import sys
import subprocess
from pathlib import Path
import numpy as np
import torch
import torchaudio.transforms as TT
from scipy.io import wavfile
from diffwave.params import params as base_params

def extract_diffwave_mel_from_wav(wav_path: Path) -> np.ndarray:

    sr, audio_np = wavfile.read(str(wav_path))

    if sr != base_params.sample_rate:
        raise ValueError(f"Invalid sample rate {sr}. Expected {base_params.sample_rate}.")

    if audio_np.dtype == np.int16:
        audio = torch.from_numpy(audio_np.astype(np.float32) / 32768.0)
    elif audio_np.dtype == np.int32:
        audio = torch.from_numpy(audio_np.astype(np.float32) / 2147483648.0)
    else:
        audio = torch.from_numpy(audio_np.astype(np.float32))

    if audio.dim() > 1:
        audio = audio.mean(dim=-1)

    audio = torch.clamp(audio, -1.0, 1.0)

    mel_args = {
        "sample_rate": sr,
        "win_length": base_params.hop_samples * 4,
        "hop_length": base_params.hop_samples,
        "n_fft": base_params.n_fft,
        "f_min": 20.0,
        "f_max": sr / 2.0,
        "n_mels": base_params.n_mels,
        "power": 1.0,
        "normalized": True,
    }
    mel_spec_transform = TT.MelSpectrogram(**mel_args)

    with torch.no_grad():
        spec = mel_spec_transform(audio)
        spec = 20 * torch.log10(torch.clamp(spec, min=1e-5)) - 20
        spec = torch.clamp((spec + 100) / 100, 0.0, 1.0)

    return spec.cpu().numpy().astype(np.float32)


def run_diffwave_inference_cli(
    project_root: Path,
    model_path: Path,
    mel_npy_path: Path,
    out_wav_path: Path,
    fast: bool = True,
    seed: int = 1234,
    threads: int = 4,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "diffwave.inference",
        str(model_path),
        "-s",
        str(mel_npy_path),
        "-o",
        str(out_wav_path),
        "--seed", str(seed),
        "--threads", str(threads),
    ]
    if fast:
        cmd.append("-f")
    subprocess.run(cmd, cwd=str(project_root), check=True)
