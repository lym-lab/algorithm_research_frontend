"""Differentiable Mozilla DeepSpeech 0.9.3 checkpoint port (not DeepSpeech2).

Architecture/preprocessing are based on the upstream v0.9.3 sources listed in
docs/SOURCES.md. No randomly initialized ASR is substituted for real weights.
The checkpoint exporter records every source tensor and its hash in an NPZ.
"""

import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def mel_matrix(fft_size=512, rate=16000, channels=40, lower=20., upper=8000.):
    """Match TF1 MfccMelFilterbank, including its excluded low FFT bins."""
    hz_per_bin = rate / fft_size
    mel = lambda f: 1127. * np.log1p(np.asarray(f) / 700.)
    edges = np.linspace(mel(lower), mel(upper), channels + 2)
    frequencies = mel(np.arange(fft_size // 2 + 1) * hz_per_bin)
    rising = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
    weights = np.maximum(0., np.minimum(rising, falling))
    weights[:int(1.5 + lower / hz_per_bin)] = 0
    weights[int(upper / hz_per_bin) + 1:] = 0
    return weights


class MozillaFrontend(nn.Module):
    """PCM units -> unnormalized MFCCs, 32ms/20ms, 26 coeffs, +/-9 context.

    Unlike torchaudio.transforms.MFCC, TF's Mfcc op sums FFT *magnitudes*,
    uses natural logarithms and scales *all* DCT rows by sqrt(2/40).
    No preemphasis, dB conversion, coefficient dropping or whitening.
    """
    def __init__(self, context=9):
        super().__init__()
        self.context = context
        self.register_buffer("window", torch.hann_window(512, periodic=True, dtype=torch.float64))
        self.register_buffer("mel", torch.from_numpy(mel_matrix()))
        dct = np.cos(np.pi / 40 * (np.arange(40)[:, None] + .5) * np.arange(26)[None, :]) * math.sqrt(2 / 40)
        self.register_buffer("dct", torch.from_numpy(dct))

    def mfcc(self, wave):
        if wave.ndim != 1 or wave.numel() < 512:
            raise ValueError("DeepSpeech requires at least 512 samples (32 ms)")
        frames = (wave.double() / 32768.).unfold(0, 512, 320) * self.window
        spectrum = torch.fft.rfft(frames, n=512)
        # TF AudioSpectrogram rounds squared magnitudes to float before Mfcc.
        power = (spectrum.real.square() + spectrum.imag.square()).float().double()
        magnitudes = power.clamp_min(1e-30).sqrt()
        return ((magnitudes @ self.mel).clamp_min(1e-12).log() @ self.dct).float()

    def forward(self, waves, lengths):
        features = []
        for wave, length in zip(waves, lengths.detach().cpu().tolist()):
            mfcc = self.mfcc(wave[:length])
            # Context is padded per utterance, before batch padding.
            padded = torch.nn.functional.pad(mfcc, (0, 0, self.context, self.context))
            features.append(padded.unfold(0, 2 * self.context + 1, 1).transpose(1, 2).flatten(1))
        return (nn.utils.rnn.pad_sequence(features, batch_first=True),
                torch.tensor([len(x) for x in features], dtype=torch.long, device=waves.device))


def reorder_lstm_gates(tensor):
    """TensorFlow i,j,f,o -> PyTorch i,f,g,o, along the final axis."""
    i, j, f, o = tensor.chunk(4, dim=-1)
    return torch.cat((i, f, j, o), dim=-1)


class DeepSpeech093(nn.Module):
    def __init__(self, weights):
        super().__init__()
        with np.load(str(weights), allow_pickle=False) as archive:
            if "__metadata__" not in archive:
                raise ValueError("use uniap.convert_deepspeech to create a versioned weights archive")
            self.metadata = json.loads(str(archive["__metadata__"].item()))
            if self.metadata.get("architecture") != "mozilla-deepspeech-0.9.3":
                raise ValueError("unsupported checkpoint architecture")
            arrays = {k: torch.from_numpy(archive[k].copy()) for k in archive.files if k != "__metadata__"}
        self.frontend = MozillaFrontend()
        self.layers = nn.ModuleDict()
        for name in ("layer_1", "layer_2", "layer_3", "layer_5", "layer_6"):
            weight, bias = arrays[name + "/weights"], arrays[name + "/bias"]
            layer = nn.Linear(weight.shape[0], weight.shape[1])
            with torch.no_grad():
                layer.weight.copy_(weight.T)
                layer.bias.copy_(bias)
            self.layers[name] = layer
        if self.layers["layer_1"].in_features != 19 * 26:
            raise ValueError("checkpoint does not use 26 MFCCs and +/-9 context")
        kernel = arrays["lstm/kernel"]
        bias = arrays["lstm/bias"]
        hidden = bias.numel() // 4
        inputs = self.layers["layer_3"].out_features
        if kernel.shape != (inputs + hidden, 4 * hidden):
            raise ValueError("unsupported TensorFlow LSTM kernel layout")
        self.rnn = nn.LSTM(inputs, hidden, batch_first=True)
        with torch.no_grad():
            reordered = reorder_lstm_gates(kernel)
            self.rnn.weight_ih_l0.copy_(reordered[:inputs].T)
            self.rnn.weight_hh_l0.copy_(reordered[inputs:].T)
            self.rnn.bias_ih_l0.copy_(reorder_lstm_gates(bias))
            self.rnn.bias_hh_l0.zero_()
        self.requires_grad_(False)
        self.eval()

    def forward(self, waves, lengths):
        x, feature_lengths = self.frontend(waves, lengths)
        for name in ("layer_1", "layer_2", "layer_3"):
            x = self.layers[name](x).clamp(0, 20)
        packed = pack_padded_sequence(x, feature_lengths.cpu(), batch_first=True, enforce_sorted=False)
        # cuDNN inference RNN cannot backpropagate to audio. Using the native
        # implementation in eval mode allows gradients while weights stay frozen.
        with torch.backends.cudnn.flags(enabled=False):
            packed_output, _ = self.rnn(packed)
        x, _ = pad_packed_sequence(packed_output, batch_first=True)
        x = self.layers["layer_5"](x).clamp(0, 20)
        return self.layers["layer_6"](x), feature_lengths
