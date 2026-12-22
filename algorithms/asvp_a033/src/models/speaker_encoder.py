"""Differentiable access to the frozen speaker encoder in the YourTTS release."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from TTS.config import load_config
from TTS.encoder.utils.generic_utils import setup_encoder_model


def cosine_loss(reference, candidate):
    """Negative cosine; maximize to separate embeddings, minimum is -1."""
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("Embeddings must have equal [batch, dimension] shapes")
    for value in (reference, candidate):
        if not torch.isfinite(value).all() or (value.norm(dim=1) <= 1e-8).any():
            raise ValueError("Embeddings must be finite and nonzero")
    return -F.cosine_similarity(reference, candidate, dim=1, eps=1e-8).mean()


class SpeakerEncoder(torch.nn.Module):
    """16kHz waveform/crop -> preemphasis -> STFT -> mel power -> H/ASP.

    forward handles crops; compute_embedding matches Coqui's ten-crop protocol.
    spectral magnitudes are AFTER preemphasis, before the mel filterbank.
    """

    def __init__(self, model_dir, device="cpu"):
        super().__init__()
        model_dir = Path(model_dir)
        self.config = load_config(model_dir / "config_se.json")
        params = self.config.model_params
        if params["model_name"] != "resnet" or not params.get("use_torch_spec"):
            raise ValueError("This adapter requires the release's torch-spec ResNet encoder")
        self.encoder = setup_encoder_model(self.config)
        self.encoder.load_checkpoint(self.config, str(model_dir / "model_se.pth"), eval=True)
        self.encoder.requires_grad_(False)
        # Reuse the upstream frontend and forward; only expose the mel-input boundary.
        self.encoder.use_torch_spec = False
        self.to(device).eval()

    @property
    def mel_transform(self):
        return self.encoder.torch_spec[1]

    def _check_waveform(self, waveform):
        if (waveform.ndim != 2 or waveform.shape[-1] <= self.mel_transform.n_fft // 2
                or waveform.shape[0] == 0 or not waveform.is_floating_point()
                or not torch.isfinite(waveform).all()):
            raise ValueError("Expected finite floating [batch, samples>256] at 16kHz")

    def stft(self, waveform):
        """Raw waveform STFT, WITHOUT preemphasis, so istft is its inverse."""
        self._check_waveform(waveform)
        t = self.mel_transform.spectrogram
        return torch.stft(waveform, n_fft=t.n_fft, hop_length=t.hop_length,
                          win_length=t.win_length, window=t.window, center=t.center,
                          pad_mode=t.pad_mode, normalized=t.normalized,
                          onesided=t.onesided, return_complex=True)

    def istft(self, spectrum, length):
        t = self.mel_transform.spectrogram
        if not torch.is_complex(spectrum) or not torch.isfinite(spectrum).all() or length <= 0:
            raise ValueError("Expected a finite complex spectrum and positive length")
        return torch.istft(spectrum, n_fft=t.n_fft, hop_length=t.hop_length,
                           win_length=t.win_length, window=t.window, center=t.center,
                           normalized=t.normalized, onesided=t.onesided, length=length)

    def encoder_spectrum(self, waveform):
        """Complex STFT of preemphasized waveform; distinct from raw stft()."""
        self._check_waveform(waveform)
        return self.stft(self.encoder.torch_spec[0](waveform))

    def embedding_from_magnitude(self, magnitude):
        if (magnitude.ndim != 3 or magnitude.shape[1] != self.mel_transform.n_fft // 2 + 1
                or not magnitude.is_floating_point() or not torch.isfinite(magnitude).all()
                or (magnitude < 0).any()):
            raise ValueError("Expected nonnegative finite [batch, 257, frames] magnitudes")
        if self.training or self.encoder.training:
            raise RuntimeError("Frozen speaker encoder must remain in eval mode")
        mel_power = self.mel_transform.mel_scale(magnitude.square())
        return self.encoder.forward(mel_power, l2_norm=True)

    def forward(self, waveform):
        return self.embedding_from_magnitude(self.encoder_spectrum(waveform).abs())

    def compute_embedding(self, waveform, num_frames=250, num_eval=10):
        """Coqui crop offsets/lengths and mean, without its no_grad decorator.

        Input must already have the same RMS normalization as AudioProcessor.
        The mean of normalized crops is intentionally NOT normalized again.
        """
        self._check_waveform(waveform)
        if waveform.shape[0] != 1 or num_frames <= 0 or num_eval <= 0:
            raise ValueError("Expected one utterance and positive crop parameters")
        size = min(waveform.shape[-1], num_frames * self.config.audio.hop_length)
        offsets = np.linspace(0, waveform.shape[-1] - size, num=num_eval).astype(int)
        crops = torch.cat([waveform[:, offset:offset + size] for offset in offsets])
        return self(crops).mean(dim=0, keepdim=True)
