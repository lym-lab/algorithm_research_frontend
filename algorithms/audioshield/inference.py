"""Single-clip AudioShield inference, adapted from WeifeiJin/AudioShield."""
import hashlib
import io
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.nn import functional as F

from models import SynthesizerTrn
from text.symbols import symbols

ROOT = Path(__file__).resolve().parent
VITS = "pretrained/vits/pretrained_vctk.pth"
PERTURBATIONS = {"official": "LS-TUAP.pth", "retrained": "results/step3_training_full/final.pth"}
HASHES = {
    VITS: "ab981615c443d935fc3a89b08137df544a1175bad99bcbbc9f59e7c3d4930043",
    PERTURBATIONS["official"]: "101216fcaca213a2e0cc000251d81ce3e11d2c8269661c289d1e6414da65bb1a",
    PERTURBATIONS["retrained"]: "586ed429889c1243f77fbd951721aeb8239373ab3bc854ff08d1c4655e75344d",
}


def load_weights(directory, name):
    path = directory / name
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != HASHES[name]:
            raise ValueError(f"{name} 校验失败，请按 README 核对版本。")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def decode_wav(content):
    try:
        with wave.open(io.BytesIO(content), "rb") as wav:
            rate = wav.getframerate()
            channels = wav.getnchannels()
            frames = wav.getnframes()
            if channels not in (1, 2) or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("请使用单声道或双声道 16 位 PCM WAV。")
            if rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
                raise ValueError("不支持此采样率，建议使用 16 kHz 或 22.05 kHz。")
            if not rate <= frames <= 5 * rate:
                raise ValueError("请上传时长为 1 至 5 秒的音频。")
            raw = wav.readframes(frames)
            if len(raw) != frames * channels * 2:
                raise ValueError("音频数据不完整，请重新导出 WAV。")
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("无法解码音频，请上传有效的 16 位 PCM WAV。") from exc
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
    return samples.mean(axis=1, dtype=np.float32) / 32768, rate


class AudioShield:
    def __init__(self, directory):
        config = json.loads((ROOT / "configs/vctk_base.json").read_text())
        audio = config["data"]
        self.rate = audio["sampling_rate"]
        self.fft = audio["filter_length"]
        self.hop = audio["hop_length"]
        self.window = torch.hann_window(audio["win_length"])
        self.model = SynthesizerTrn(
            len(symbols), self.fft // 2 + 1, config["train"]["segment_size"] // self.hop,
            n_speakers=audio["n_speakers"], **config["model"]
        ).eval()
        self.model.load_state_dict(load_weights(directory, VITS)["model"])
        self.perturbations = {}
        for mode, name in PERTURBATIONS.items():
            if mode == "official" or (directory / name).exists():
                self.perturbations[mode] = load_weights(directory, name)["LS-TUAP"]

    @torch.inference_mode()
    def convert(self, samples, rate, mode):
        # Match VITS's native rate before STFT. Pad the last hop, then trim the result.
        waveform = torch.from_numpy(resample_poly(samples, self.rate, rate)).unsqueeze(0)
        pad = (self.fft - self.hop) // 2
        waveform = F.pad(waveform, (pad, pad + (-waveform.size(1)) % self.hop), mode="reflect")
        spec = torch.stft(waveform, self.fft, self.hop, window=self.window,
                          center=False, return_complex=True).abs()
        lengths = torch.tensor([spec.size(2)])
        speaker = self.model.emb_g(torch.tensor([0])).unsqueeze(-1)
        # The posterior samples noise even in eval mode. Keep sample comparisons repeatable.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1234)
            z, _, _, mask = self.model.enc_q(spec, lengths, g=speaker)
        latent = self.model.flow(z, mask, g=speaker)
        restored = self.model.flow(latent, mask, g=speaker, reverse=True)
        delta = self.perturbations[mode]
        tiled = delta.repeat(1, 1, math.ceil(restored.size(2) / delta.size(2)))
        protected = restored + tiled[:, :, :restored.size(2)]
        output = self.model.dec(protected * mask, g=speaker)[0, 0].numpy()
        output = resample_poly(output, 16000, self.rate)[:round(len(samples) * 16000 / rate)]
        if not np.isfinite(output).all():
            raise RuntimeError("Non-finite audio output")
        pcm = np.clip(np.rint(output * 32768), -32768, 32767).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        return buffer.getvalue()
