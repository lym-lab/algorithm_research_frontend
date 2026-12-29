"""Optional, strictly local wav2vec2/HuBERT feature extraction helpers."""

from __future__ import annotations

from typing import Any
from pathlib import Path

import torch
import torch.nn.functional as F

from .system import align_frames


def load_ssl_encoder(model_path: str, device: str | torch.device):
    """Load a Hugging Face audio encoder from a local directory only."""
    try:
        from transformers import AutoFeatureExtractor, AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "SSL extraction requires `transformers`; install it and provide a local model directory"
        ) from exc
    extractor = AutoFeatureExtractor.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    hidden = getattr(model.config, "hidden_size", None)
    if hidden is None:
        raise ValueError(f"cannot determine SSL hidden_size from {model_path}")
    return extractor, model, int(hidden), Path(model_path).resolve().as_posix()


@torch.no_grad()
def extract_ssl_frames(waveform: torch.Tensor, source_sample_rate: int,
                       target_frames: int, extractor: Any, model: Any,
                       device: str | torch.device) -> torch.Tensor:
    """Extract a frozen SSL representation and interpolate it to codec frames."""
    if waveform.ndim == 2:
        if waveform.shape[0] != 1:
            raise ValueError("SSL extraction currently expects one utterance at a time")
        waveform = waveform[0]
    if waveform.ndim != 1:
        raise ValueError("waveform must be mono [samples]")
    expected_rate = int(getattr(extractor, "sampling_rate", source_sample_rate))
    audio = waveform.detach().float().cpu().numpy()
    if expected_rate != source_sample_rate:
        new_length = max(1, round(len(audio) * expected_rate / source_sample_rate))
        audio = F.interpolate(
            torch.from_numpy(audio)[None, None], size=new_length,
            mode="linear", align_corners=False,
        )[0, 0].numpy()
    inputs = extractor(audio, sampling_rate=expected_rate, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    output = model(**inputs)
    hidden = output.last_hidden_state
    return align_frames(hidden, target_frames)[0]
