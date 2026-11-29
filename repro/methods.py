import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from distortions import resample


@contextlib.contextmanager
def working_directory(directory):
    original = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(original)


def waveform(audio, device):
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)[None, None]


def as_audio(value):
    return value.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1)


class AlignMark:
    def __init__(self, root, device, checkpoint=None, variant="full"):
        self.device = device
        self.variant = variant
        released = root / "AlignMark"
        sys.path.insert(0, str(released))
        from main import build_cfg
        from inferencer import WatermarkInferencer

        with working_directory(released):
            self.inferencer = WatermarkInferencer(build_cfg(device))
            if variant == "no_pyramid":
                from variants import without_pyramid
                without_pyramid(self.inferencer.model.detector)
                self.inferencer.model.to(device)
            checkpoint = checkpoint or released / "weight.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            self.inferencer.load_model(str(checkpoint))
        self.inferencer.fusion_model.eval()

    def embed(self, audio, bits, rate):
        model = self.inferencer
        source = waveform(audio, self.device)
        bits = torch.tensor([bits], dtype=torch.long, device=self.device)
        latent = model.vae.encode(source)
        pseudo = model.vae.decode(model.model(latent, bits))
        length = min(source.shape[-1], pseudo.shape[-1])
        if self.variant == "no_fusion":
            return as_audio(pseudo[..., :length])
        return as_audio(model.fusion_model(source[..., :length], pseudo[..., :length]))

    def decode(self, audio, rate):
        result = self.inferencer.model.decode_watermark(waveform(audio, self.device))
        return as_audio(result[-1]).astype(np.uint8)


class AudioSeal:
    def __init__(self, root, device):
        from audioseal import AudioSeal as Library

        self.device = device
        self.generator = Library.load_generator(str(root / "AudioSeal" / "generator_base.pth"),
                                               nbits=16).to(device).eval()
        self.detector = Library.load_detector(str(root / "AudioSeal" / "detector_base.pth"),
                                             nbits=16).to(device).eval()

    def embed(self, audio, bits, rate):
        source = waveform(audio, self.device)
        message = torch.tensor([bits], dtype=torch.int64, device=self.device)
        watermark = self.generator.get_watermark(source, rate, message=message)
        return as_audio(source + watermark)

    def decode(self, audio, rate):
        _, message = self.detector.detect_watermark(waveform(audio, self.device), sample_rate=rate)
        return as_audio(message).astype(np.uint8)


class WavMark:
    def __init__(self, root, device):
        upstream_code = root / "WavMarkArchive" / "src"
        if upstream_code.is_dir():
            sys.path.insert(0, str(upstream_code))
        import wavmark

        self.library = wavmark
        checkpoint, = (root / "WavMarkWeights").glob("*.model.pkl")
        self.model = wavmark.load_model(str(checkpoint)).to(device).eval()

    def embed(self, audio, bits, rate):
        padded = np.pad(audio, (0, max(0, rate - len(audio))))
        result, _ = self.library.encode_watermark(self.model, padded, np.asarray(bits), show_progress=False)
        return np.asarray(result, dtype=np.float32)[:len(audio)]

    def decode(self, audio, rate):
        message, _ = self.library.decode_watermark(self.model, audio, show_progress=False)
        return np.zeros(16, dtype=np.uint8) if message is None else np.asarray(message, dtype=np.uint8)


class VoiceMark:
    def __init__(self, root, device):
        released = root / "VoiceMark"
        sys.path[:0] = [str(released), str(root / "AlignMark")]
        from infer import WatermarkSolver

        with working_directory(released):
            self.solver = WatermarkSolver()
            checkpoint = released / "voicemark.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            self.solver.load_model(checkpoint_dir=str(released), checkpoint_name=checkpoint.name, strict=True)
        self.device = device
        self.model = self.solver.model.to(device).eval()

    def embed(self, audio, bits, rate):
        message = torch.tensor([bits], dtype=torch.long, device=self.device)
        return as_audio(self.model(waveform(audio, self.device), message=message)["recon_wm"])

    def decode(self, audio, rate):
        _, bits, _ = self.model.detect_watermark(waveform(audio, self.device))
        return as_audio(bits).astype(np.uint8)


class WMCodec:
    def __init__(self, root, device):
        released = root / "WMCodec"
        sys.path.insert(0, str(released))
        from env import AttrDict
        from meldataset import mel_spectrogram
        from models import Encoder, Generator, Quantizer
        from watermark import Watermark_Decoder, Watermark_Encoder

        self.mel_spectrogram = mel_spectrogram
        self.device = device
        weights = root / "WMCodecWeights"
        self.config = AttrDict(json.loads((weights / "config.json").read_text()))
        self.rate = self.config.sampling_rate
        checkpoint = torch.load(weights / "g_00150000", map_location="cpu", weights_only=True)
        self.generator = Generator(self.config)
        self.encoder = Encoder(self.config)
        self.quantizer = Quantizer(self.config, "Audio")
        self.embedder = Watermark_Encoder(self.config)
        self.detector = Watermark_Decoder(self.config)
        for key, model in [
            ("generator", self.generator), ("encoder", self.encoder), ("quantizer_Audio", self.quantizer),
            ("watermark_encoder", self.embedder), ("watermark_decoder", self.detector),
        ]:
            model.load_state_dict(checkpoint[key], strict=True)
            model.to(device).eval()
        self.generator.remove_weight_norm()
        self.encoder.remove_weight_norm()

    def embed(self, audio, bits, rate):
        bits = np.asarray(bits).reshape(4, 4)
        digits = np.dot(bits, [8, 4, 2, 1])
        message = torch.tensor(digits, device=self.device).unsqueeze(0)
        encoded = self.encoder(waveform(resample(audio, rate, self.rate), self.device), self.embedder(message))
        quantized, _, _ = self.quantizer(encoded)
        return resample(as_audio(self.generator(quantized)), self.rate, rate)[:len(audio)]

    def decode(self, audio, rate):
        config = self.config
        original = waveform(resample(audio, rate, self.rate), self.device).squeeze(1)
        mel = self.mel_spectrogram(original, config.n_fft, config.num_mels, config.sampling_rate,
                                   config.hop_size, config.win_size, config.fmin, config.fmax_for_loss)
        _, digits = self.detector(mel)
        return np.array([int(char) for digit in as_audio(digits).astype(int) for char in f"{digit:04b}"],
                        dtype=np.uint8)


class TimbreWM:
    def __init__(self, root, device):
        from timbre_adapter import load_timbre

        self.model = load_timbre(root, device)
        self.device = device
        self.rate = self.model.sample_rate

    def embed(self, audio, bits, rate):
        original = waveform(resample(audio, rate, self.rate), self.device)
        bits = torch.tensor([bits], device=self.device)
        return resample(as_audio(self.model.embed(original, bits)), self.rate, rate)[:len(audio)]

    def decode(self, audio, rate):
        source = waveform(resample(audio, rate, self.rate), self.device)
        return as_audio(self.model.decode(source)).astype(np.uint8)


METHODS = {
    "WavMark": WavMark,
    "AudioSeal": AudioSeal,
    "TimbreWM": TimbreWM,
    "VoiceMark": VoiceMark,
    "WMCodec": WMCodec,
    "Ours": AlignMark,
}
