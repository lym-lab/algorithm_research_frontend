import functools
import importlib
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import soundfile as sf
import torch

from distortions import add_noise, resample
from methods import as_audio, waveform, working_directory


class Reconstructions:
    def __init__(self, upstream, device, protocol):
        self.upstream = upstream
        self.device = device
        self.protocol = protocol

    def apply(self, name, audio, rate, rng):
        reconstruct, model_rate = self.load(name)
        source = resample(audio, rate, model_rate)
        if name == "ClearerVoice":
            source = add_noise(source, rng.standard_normal(len(source)), self.protocol[name]["input_snr_db"])
        reconstructed = reconstruct(source.astype(np.float32))
        restored = resample(reconstructed, model_rate, rate)
        return np.clip(restored[:len(audio)], -1, 1).astype(np.float32)

    @functools.lru_cache(maxsize=6)
    def load(self, name):
        match name:
            case "ClearerVoice":
                return self.clearervoice(), 16000
            case "EnCodec":
                return self.encodec(), 24000
            case "FACodec":
                return self.facodec(), 16000
            case "SpeechTokenizer":
                return self.speech_tokenizer(), 16000
            case "Vocos":
                return self.vocos(), 24000
            case "HiFiGAN":
                return self.hifigan(), 22050
            case _:
                raise KeyError(name)

    def speech_tokenizer(self):
        released = self.upstream / "AlignMark" / "speechtokenizer"
        package_name = "_alignmark_released_codec"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(released)]
            sys.modules[package_name] = package
        SpeechTokenizer = importlib.import_module(f"{package_name}.model").SpeechTokenizer
        pretrained = released / "pretrained_model"
        model = SpeechTokenizer.load_from_checkpoint(
            pretrained / "speechtokenizer_hubert_avg_config.json", pretrained / "SpeechTokenizer.pt",
        ).to(self.device).eval()
        return lambda source: as_audio(model(waveform(source, self.device)))

    def encodec(self):
        from encodec import EncodecModel

        model = EncodecModel.encodec_model_24khz().to(self.device).eval()
        model.set_target_bandwidth(self.protocol["EnCodec"]["bandwidth_kbps"])
        return lambda source: as_audio(model(waveform(source, self.device)))

    def vocos(self):
        from vocos import Vocos

        released = self.upstream / "Vocos"
        model = Vocos.from_hparams(str(released / "config.yaml"))
        weights = torch.load(released / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.to(self.device).eval()
        return lambda source: as_audio(model(waveform(source, self.device).squeeze(1)))

    def facodec(self):
        source_root = self.upstream / "AmphionArchive" / "models" / "codec"
        sys.path.insert(0, str(source_root))
        from ns3_codec import FACodecEncoder, FACodecDecoder

        released = self.upstream / "FACodec"
        encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        decoder = FACodecDecoder(
            in_channels=256, upsample_initial_channel=1024, ngf=32, up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3, vq_dim=256, codebook_dim=8,
            codebook_size_prosody=10, codebook_size_content=10, codebook_size_residual=10,
            use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True,
        )
        encoder.load_state_dict(torch.load(released / "ns3_facodec_encoder.bin", map_location="cpu", weights_only=True))
        decoder.load_state_dict(torch.load(released / "ns3_facodec_decoder.bin", map_location="cpu", weights_only=True))
        encoder.to(self.device).eval()
        decoder.to(self.device).eval()

        def reconstruct(source):
            length = len(source)
            padding = -length % 200
            x = waveform(np.pad(source, (0, padding)), self.device)
            latents = encoder(x)
            _, codes, _, _, speaker = decoder(latents, eval_vq=False, vq=True)
            representation = decoder.vq2emb(codes, use_residual_code=self.protocol["FACodec"]["residual_quantizers"])
            return as_audio(decoder.inference(representation, speaker))[:length]

        return reconstruct

    def hifigan(self):
        from speechbrain.inference.vocoders import HIFIGAN
        from speechbrain.lobes.models.FastSpeech2 import mel_spectrogram

        released = self.upstream / "HiFiGAN"
        model = HIFIGAN.from_hparams(source=str(released), savedir=str(released / "loaded"),
                                     run_opts={"device": self.device})

        def reconstruct(source):
            mel, _ = mel_spectrogram(
                audio=waveform(source, self.device).flatten(), sample_rate=22050,
                hop_length=256, win_length=None, n_fft=1024, n_mels=80, f_min=0, f_max=8000,
                power=1, normalized=False, min_max_energy_norm=True,
                norm="slaney", mel_scale="slaney", compression=True,
            )
            return as_audio(model.decode_batch(mel))

        return reconstruct

    def clearervoice(self):
        from clearvoice import ClearVoice

        model_name = self.protocol["ClearerVoice"]["model"]
        checkpoint_root = self.upstream / "ClearerVoice"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        checkpoints = checkpoint_root / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        link = checkpoints / model_name
        if not link.exists():
            link.symlink_to(self.upstream / "FRCRN", target_is_directory=True)
        with working_directory(checkpoint_root):
            model = ClearVoice(task="speech_enhancement", model_names=[model_name])

        def reconstruct(source):
            with tempfile.TemporaryDirectory(prefix="alignmark-clearvoice-") as directory:
                path = Path(directory) / "input.wav"
                sf.write(path, source, 16000, subtype="PCM_16")
                with working_directory(checkpoint_root):
                    result = model(input_path=str(path), online_write=False)
                return np.asarray(result, dtype=np.float32).reshape(-1)

        return reconstruct
