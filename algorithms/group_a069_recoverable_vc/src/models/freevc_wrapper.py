"""
FreeVC (ICASSP 2023) Black-box One-shot Voice Conversion Wrapper.
Clean, dependency-light wrapper (no webrtcvad or torchvision required) using:
  - checkpoints/freevc/freevc.pth
  - checkpoints/freevc/speaker_encoder/ckpt/pretrained_bak_5805000.pt
  - checkpoints/freevc/wavlm/WavLM-Large.pt (or HF transformers fallback)
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn


FREEVC_REPO = r"E:\speech_project\third_party\FreeVC"


class _HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                v = _HParams(**v)
            self[k] = v

    def __setitem__(self, k, v):
        setattr(self, k, v)

    def __getitem__(self, k):
        return getattr(self, k)

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()


class _FreeVCSpeakerEncoder(nn.Module):
    """Exact GE2E LSTM speaker encoder from OlaWod/FreeVC without webrtcvad dependency."""

    def __init__(self, weights_fpath: str, device: torch.device):
        super().__init__()
        self.sampling_rate = 16000
        self.mel_window_length = 25
        self.mel_window_step = 10
        self.mel_n_channels = 40
        self.partials_n_frames = 160

        self.lstm = nn.LSTM(40, 256, 3, batch_first=True)
        self.linear = nn.Linear(256, 256)
        self.relu = nn.ReLU()
        self.device = device

        ckpt = torch.load(weights_fpath, map_location="cpu", weights_only=False)
        self.load_state_dict(ckpt["model_state"], strict=False)
        self.to(device).eval()

    def forward(self, mels: torch.FloatTensor) -> torch.FloatTensor:
        _, (hidden, _) = self.lstm(mels)
        embeds_raw = self.relu(self.linear(hidden[-1]))
        return embeds_raw / (torch.norm(embeds_raw, dim=1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def embed_utterance(self, wav: np.ndarray, rate: float = 1.3, min_coverage: float = 0.75) -> np.ndarray:
        sr = self.sampling_rate
        samples_per_frame = int(sr * self.mel_window_step / 1000)
        n_frames = int(np.ceil((len(wav) + 1) / samples_per_frame))
        frame_step = int(np.round((sr / rate) / samples_per_frame))

        wav_slices, mel_slices = [], []
        steps = max(1, n_frames - self.partials_n_frames + frame_step + 1)
        for i in range(0, steps, frame_step):
            mel_slices.append(slice(i, i + self.partials_n_frames))
            wav_slices.append(slice(i * samples_per_frame, (i + self.partials_n_frames) * samples_per_frame))

        last = wav_slices[-1]
        cov = (len(wav) - last.start) / max(1, (last.stop - last.start))
        if cov < min_coverage and len(mel_slices) > 1:
            mel_slices = mel_slices[:-1]
            wav_slices = wav_slices[:-1]

        max_len = wav_slices[-1].stop
        if max_len >= len(wav):
            wav = np.pad(wav, (0, max_len - len(wav)), "constant")

        mel = librosa.feature.melspectrogram(
            y=wav.astype(np.float32),
            sr=sr,
            n_fft=int(sr * self.mel_window_length / 1000),
            hop_length=int(sr * self.mel_window_step / 1000),
            n_mels=self.mel_n_channels,
        ).astype(np.float32).T

        mels = np.stack([mel[s] for s in mel_slices], axis=0)
        partial_embeds = self(torch.from_numpy(mels).to(self.device)).cpu().numpy()
        raw_embed = np.mean(partial_embeds, axis=0)
        return (raw_embed / (np.linalg.norm(raw_embed, 2) + 1e-8)).astype(np.float32)


class FreeVCWrapper:
    def __init__(
        self,
        freevc_ckpt: str = r"E:\speech_project\checkpoints\freevc\freevc.pth",
        spk_ckpt: str = r"E:\speech_project\checkpoints\freevc\speaker_encoder\ckpt\pretrained_bak_5805000.pt",
        hpfile: str = r"E:\speech_project\third_party\FreeVC\configs\freevc.json",
        wavlm_local_path: str = r"E:\speech_project\checkpoints\freevc\wavlm\WavLM-Large.pt",
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if FREEVC_REPO not in sys.path:
            sys.path.insert(0, FREEVC_REPO)

        from models import SynthesizerTrn

        with open(hpfile, "r", encoding="utf-8") as f:
            self.hps = _HParams(**json.load(f))
        self.sample_rate = int(self.hps.data.sampling_rate)

        self.net_g = SynthesizerTrn(
            self.hps.data.filter_length // 2 + 1,
            self.hps.train.segment_size // self.hps.data.hop_length,
            **self.hps.model.__dict__,
        ).to(self.device)
        self.net_g.eval()

        ckpt = torch.load(freevc_ckpt, map_location="cpu", weights_only=False)
        saved_state = ckpt["model"]
        state = self.net_g.state_dict()
        new_state = {k: saved_state.get(k, v) for k, v in state.items()}
        self.net_g.load_state_dict(new_state, strict=False)

        self.smodel = _FreeVCSpeakerEncoder(spk_ckpt, device=self.device)

        if wavlm_local_path and os.path.exists(wavlm_local_path):
            from wavlm import WavLM, WavLMConfig
            wckpt = torch.load(wavlm_local_path, map_location="cpu", weights_only=False)
            cfg = WavLMConfig(wckpt["cfg"])
            self.cmodel = WavLM(cfg).to(self.device)
            self.cmodel.load_state_dict(wckpt["model"])
            self.cmodel.eval()
            self._use_hf_wavlm = False
        else:
            from transformers import WavLMModel
            self.cmodel = WavLMModel.from_pretrained("microsoft/wavlm-large").to(self.device)
            self.cmodel.eval()
            self._use_hf_wavlm = True

    @torch.no_grad()
    def convert_files(self, content_path: str, speaker_path: str, out_path: Optional[str] = None) -> np.ndarray:
        wav_tgt, _ = librosa.load(speaker_path, sr=self.sample_rate, mono=True)
        wav_tgt, _ = librosa.effects.trim(wav_tgt, top_db=20)
        g_tgt = self.smodel.embed_utterance(wav_tgt)
        g_tgt = torch.from_numpy(g_tgt).unsqueeze(0).to(self.device)

        wav_src, _ = librosa.load(content_path, sr=self.sample_rate, mono=True)
        wav_src_t = torch.from_numpy(wav_src.astype(np.float32)).unsqueeze(0).to(self.device)

        if self._use_hf_wavlm:
            c = self.cmodel(wav_src_t).last_hidden_state.transpose(1, 2)
        else:
            c = self.cmodel.extract_features(wav_src_t)[0].transpose(1, 2)

        audio = self.net_g.infer(c, g=g_tgt)[0][0].cpu().float().numpy()
        if out_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            sf.write(out_path, audio, self.sample_rate)
        return audio
