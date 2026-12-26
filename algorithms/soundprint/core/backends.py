from pathlib import Path
import sys

import soundfile
import torch
from torch.nn import functional as F
from torchaudio.functional import resample
import yaml

from protocol import BITS


RATE = 22050
HOP = 256
FFT = 1024
SIZE = 512
SAMPLES = (SIZE - 1) * HOP


def checkpoint_window_length(state, candidate_lengths):
    # The DC Fourier row equals the padded Hann window. The checkpoint stores
    # the basis but does not store the window length used by the inverse STFT.
    window = state["stft.forward_basis"][0, 0]
    for length in dict.fromkeys(candidate_lengths):
        pad = FFT - length
        candidate = torch.hann_window(length, dtype=torch.float64).to(window.dtype)
        if torch.allclose(window, F.pad(candidate, (pad // 2, pad - pad // 2)), atol=3e-7):
            return length
    raise ValueError("Timbre checkpoint STFT window differs from the supported Hann windows")


def load_audio(path, timing=None):
    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    if not audio.shape[0]:
        raise ValueError(f"Empty audio file: {path}")
    waveform = resample(torch.from_numpy(audio).mean(dim=1)[None, None], rate, RATE)
    if timing is not None:
        length=waveform.shape[-1]
        timing.update(original_frames=audio.shape[0],original_rate=rate,resampled_samples=length,
                      pad_samples=max(0,SAMPLES-length),trim_samples=max(0,length-SAMPLES))
    waveform = waveform[..., :SAMPLES]
    waveform = F.pad(waveform, (0, SAMPLES - waveform.shape[-1]))
    if not torch.isfinite(waveform).all():
        raise ValueError(f"Non-finite samples: {path}")
    return waveform


class Timbre:
    def __init__(self, root, checkpoint, device, num_bits=None):
        self.num_bits = BITS if num_bits is None else num_bits
        source = Path(root).resolve() / "watermarking_model"
        if not (source / "model" / "conv2_modules.py").is_file():
            raise FileNotFoundError(f"Expected the official Timbre checkout at {root}")
        # The pinned upstream STFT uses an absolute `from frequency import ...`.
        sys.path[:0] = [str(source), str(source / "distortions")]
        from model.conv2_modules import Decoder, Encoder

        process = yaml.safe_load((source / "config/process.yaml").read_text(encoding="utf-8"))
        config = yaml.safe_load((source / "config/model.yaml").read_text(encoding="utf-8"))
        if process["audio"]["sample_rate"] != RATE or (process["mel"]["n_fft"],
                process["mel"]["hop_length"]) != (FFT, HOP):
            raise ValueError("Unsupported Timbre spectral configuration")
        config["robust"] = False
        args = (process, config, self.num_bits, process["audio"]["win_len"], config["dim"]["embedding"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder = Encoder(*args)
        self.decoder = Decoder(*args)
        candidates = (self.encoder.stft.win_length, process["mel"]["win_length"])
        encoder_window = checkpoint_window_length(state["encoder"], candidates)
        decoder_window = checkpoint_window_length(state["decoder"], candidates)
        if encoder_window != decoder_window:
            raise ValueError("Timbre encoder and decoder checkpoints use different windows")
        self.encoder.load_state_dict(state["encoder"])
        keys = self.decoder.load_state_dict(state["decoder"], strict=False)
        # The checkpoint also stores Mel buffers that the conv2 decoder does not use.
        unused_mel_buffers = {
            "mel_transform.mel_basis",
            "mel_transform.mel_to_linear_basis",
            "mel_transform.stft_fn.forward_basis",
            "mel_transform.stft_fn.inverse_basis",
        }
        unknown_keys = [
            key for key in keys.unexpected_keys
            if not key.startswith("dl.") and key not in unused_mel_buffers
        ]
        if keys.missing_keys or unknown_keys:
            raise ValueError(f"Decoder checkpoint is incompatible: {keys}")
        self.encoder.stft.win_length = encoder_window
        self.decoder.stft.win_length = decoder_window
        self.encoder.to(device).eval().requires_grad_(False)
        self.decoder.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def embed(self, waveform, bits):
        signal, _ = self.encoder(waveform, bits[:, None].float() * 2 - 1)
        if signal.shape != waveform.shape or not torch.isfinite(signal).all():
            raise RuntimeError("Unexpected Timbre encoder output")
        return signal

    def magnitude(self, waveform):
        magnitude, _ = self.decoder.stft.transform(waveform)
        if magnitude.shape[-2:] != (SIZE + 1, SIZE):
            raise RuntimeError(f"Unexpected Timbre spectrum shape: {tuple(magnitude.shape)}")
        return magnitude.unsqueeze(1)

    def decode_magnitude(self, magnitude):
        # Equivalent to the suffix of the official conv2 Decoder.forward.
        features = self.decoder.EX(magnitude).squeeze(1)
        return self.decoder.msg_linear_out(features.mean(dim=2, keepdim=True).transpose(1, 2))

    def bits(self, waveform):
        return self._hard_bits(self.decoder(waveform))

    def _hard_bits(self, logits):
        if logits.ndim != 3 or logits.shape[1:] != (1, self.num_bits) or not torch.isfinite(logits).all():
            raise RuntimeError("Unexpected or non-finite Timbre decoder output")
        return logits.squeeze(1) > 0

    def restore_magnitude(self, magnitude, expert):
        restored = expert(magnitude[:, :, :-1]).clamp_min(0)
        return torch.cat((restored, magnitude[:, :, -1:]), dim=2)

    def restore_bits(self, waveform, expert):
        restored = self.restore_magnitude(self.magnitude(waveform), expert)
        return self._hard_bits(self.decode_magnitude(restored))


def load_codec(name, device, dac_checkpoint, *, encodec_bandwidth=6.0):
    if name == "encodec":
        from encodec import EncodecModel
        model = EncodecModel.encodec_model_24khz().to(device).eval()
        model.set_target_bandwidth(encodec_bandwidth)
    elif name == "dac":
        import dac
        if not dac_checkpoint:
            raise ValueError("Provide --dac-checkpoint with the official 44.1 kHz / 8 kbps weight")
        model = dac.DAC.load(str(dac_checkpoint)).to(device).eval()
        if model.sample_rate != 44100 or model.n_codebooks != 9:
            raise ValueError("Expected the 44.1 kHz / 9 codebook DAC model")
    else:
        raise ValueError(f"Unknown codec {name}")

    @torch.no_grad()
    def roundtrip(waveform):
        native = resample(waveform, RATE, model.sample_rate)
        if name == "encodec":
            decoded = model.decode(model.encode(native))
        else:
            decoded = model(native, model.sample_rate, n_quantizers=9)["audio"]
        if decoded.shape[-1] < native.shape[-1]:
            raise RuntimeError(f"{name} returned a shorter waveform than expected")
        signal = resample(decoded[..., :native.shape[-1]], model.sample_rate, RATE)
        signal = signal[..., :waveform.shape[-1]]
        if signal.shape != waveform.shape or not torch.isfinite(signal).all():
            raise RuntimeError(f"Invalid decoded signal from {name}")
        return signal

    return roundtrip
