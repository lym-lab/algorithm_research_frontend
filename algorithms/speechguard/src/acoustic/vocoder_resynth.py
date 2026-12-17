from __future__ import annotations

import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

VOCODER_SR = 22050
MEL_PARAMS = dict(
    sample_rate=VOCODER_SR,
    n_fft=1024,
    win_length=1024,
    hop_length=256,
    f_min=0.0,
    f_max=8000.0,
    n_mels=80,
    power=1.0,
    norm="slaney",
    mel_scale="slaney",
    center=True,
    pad_mode="reflect",
)

_vocoder_cache = {}


def load_vocoder(device: str = "cuda:0", savedir: str | None = None):
    import torch
    from speechbrain.inference.vocoders import HIFIGAN
    from speechbrain.utils.fetching import LocalStrategy

    key = device
    if key in _vocoder_cache:
        return _vocoder_cache[key]
    savedir = savedir or os.path.join(PROJ, "data", "pretrained", "hifigan-libritts-22050")
    voc = HIFIGAN.from_hparams(
        source="speechbrain/tts-hifigan-libritts-22050Hz",
        savedir=savedir,
        run_opts={"device": device},
        local_strategy=(
            LocalStrategy.COPY_SKIP_CACHE if sys.platform == "win32" else LocalStrategy.SYMLINK
        ),
    )
    _vocoder_cache[key] = (voc, torch)
    return _vocoder_cache[key]


def resynthesize(wav16k: np.ndarray, device: str = "cuda:0",
                 norm: str = "ln") -> np.ndarray:
    import torch
    import torchaudio

    voc, _ = load_vocoder(device)
    mel_fn = torchaudio.transforms.MelSpectrogram(
        window_fn=torch.hann_window, **MEL_PARAMS
    ).to(device)

    w = torch.as_tensor(np.asarray(wav16k, np.float32)).unsqueeze(0)
    w22 = torchaudio.functional.resample(w, 16000, VOCODER_SR).to(device)
    mel = mel_fn(w22)
    if norm == "ln":
        mel = torch.log(torch.clamp(mel, min=1e-5))
    else:
        mel = torch.log10(torch.clamp(mel, min=1e-5))
    with torch.no_grad():
        out = voc.decode_batch(mel)
    out = out.squeeze().detach().cpu().numpy().ravel()
    out16 = torchaudio.functional.resample(
        torch.as_tensor(out).unsqueeze(0), VOCODER_SR, 16000
    ).squeeze().numpy()
    rms_in = np.sqrt(np.mean(wav16k ** 2) + 1e-12)
    rms_out = np.sqrt(np.mean(out16 ** 2) + 1e-12)
    out16 = out16 * (rms_in / rms_out)
    return np.clip(out16, -1.0, 1.0)
