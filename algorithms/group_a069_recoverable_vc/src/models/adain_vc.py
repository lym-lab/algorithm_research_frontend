"""
AdaIN-VC (Chou et al., Interspeech 2019) wrapper & modern librosa-compatible audio utilities.
Architecture adapted from:
- jjery2243542/adaptive_voice_conversion
- cyhuang-tw/attack-vc (Defending Your Voice, SLT 2021)
"""
from __future__ import annotations

import copy
import os
import pickle
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.signal import lfilter
from torch import Tensor
from torch.nn.utils import spectral_norm


def pad_layer(inp: Tensor, layer: nn.Module, pad_type: str = "reflect") -> Tensor:
    kernel_size = layer.kernel_size[0]
    if kernel_size % 2 == 0:
        pad = (kernel_size // 2, kernel_size // 2 - 1)
    else:
        pad = (kernel_size // 2, kernel_size // 2)
    inp = F.pad(inp, pad=pad, mode=pad_type)
    return layer(inp)


def pixel_shuffle_1d(inp: Tensor, scale_factor: int = 2) -> Tensor:
    batch_size, channels, in_width = inp.size()
    channels //= scale_factor
    out_width = in_width * scale_factor
    inp_view = inp.contiguous().view(batch_size, channels, scale_factor, in_width)
    shuffle_out = inp_view.permute(0, 1, 3, 2).contiguous()
    return shuffle_out.view(batch_size, channels, out_width)


def upsample(x: Tensor, scale_factor: float = 2.0) -> Tensor:
    return F.interpolate(x, scale_factor=scale_factor, mode="nearest")


def append_cond(x: Tensor, cond: Tensor) -> Tensor:
    p = cond.size(1) // 2
    mean, std = cond[:, :p], cond[:, p:]
    return x * std.unsqueeze(dim=2) + mean.unsqueeze(dim=2)


def conv_bank(x: Tensor, module_list: nn.ModuleList, act: nn.Module, pad_type: str = "reflect") -> Tensor:
    outs = [act(pad_layer(x, layer, pad_type)) for layer in module_list]
    return torch.cat(outs + [x], dim=1)


def get_act(act: str) -> nn.Module:
    return nn.LeakyReLU() if act == "lrelu" else nn.ReLU()


class ContentEncoder(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_h: int,
        c_out: int,
        kernel_size: int,
        bank_size: int,
        bank_scale: int,
        c_bank: int,
        n_conv_blocks: int,
        subsample: List[int],
        act: str,
        dropout_rate: float,
    ):
        super().__init__()
        self.n_conv_blocks = n_conv_blocks
        self.subsample = subsample
        self.act = get_act(act)
        self.conv_bank = nn.ModuleList(
            [nn.Conv1d(c_in, c_bank, kernel_size=k) for k in range(bank_scale, bank_size + 1, bank_scale)]
        )
        in_channels = c_bank * (bank_size // bank_scale) + c_in
        self.in_conv_layer = nn.Conv1d(in_channels, c_h, kernel_size=1)
        self.first_conv_layers = nn.ModuleList(
            [nn.Conv1d(c_h, c_h, kernel_size=kernel_size) for _ in range(n_conv_blocks)]
        )
        self.second_conv_layers = nn.ModuleList(
            [nn.Conv1d(c_h, c_h, kernel_size=kernel_size, stride=sub) for sub, _ in zip(subsample, range(n_conv_blocks))]
        )
        self.norm_layer = nn.InstanceNorm1d(c_h, affine=False)
        self.mean_layer = nn.Conv1d(c_h, c_out, kernel_size=1)
        self.std_layer = nn.Conv1d(c_h, c_out, kernel_size=1)
        self.dropout_layer = nn.Dropout(p=dropout_rate)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        out = conv_bank(x, self.conv_bank, act=self.act)
        out = pad_layer(out, self.in_conv_layer)
        out = self.norm_layer(out)
        out = self.act(out)
        out = self.dropout_layer(out)
        for l in range(self.n_conv_blocks):
            y = pad_layer(out, self.first_conv_layers[l])
            y = self.norm_layer(y)
            y = self.act(y)
            y = self.dropout_layer(y)
            y = pad_layer(y, self.second_conv_layers[l])
            y = self.norm_layer(y)
            y = self.act(y)
            y = self.dropout_layer(y)
            if self.subsample[l] > 1:
                out = F.avg_pool1d(out, kernel_size=self.subsample[l], ceil_mode=True)
            out = y + out
        mu = pad_layer(out, self.mean_layer)
        log_sigma = pad_layer(out, self.std_layer)
        return mu, log_sigma


class SpeakerEncoder(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_h: int,
        c_out: int,
        kernel_size: int,
        bank_size: int,
        bank_scale: int,
        c_bank: int,
        n_conv_blocks: int,
        n_dense_blocks: int,
        subsample: List[int],
        act: str,
        dropout_rate: float,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_h = c_h
        self.c_out = c_out
        self.kernel_size = kernel_size
        self.n_conv_blocks = n_conv_blocks
        self.n_dense_blocks = n_dense_blocks
        self.subsample = subsample
        self.act = get_act(act)
        self.conv_bank = nn.ModuleList(
            [nn.Conv1d(c_in, c_bank, kernel_size=k) for k in range(bank_scale, bank_size + 1, bank_scale)]
        )
        in_channels = c_bank * (bank_size // bank_scale) + c_in
        self.in_conv_layer = nn.Conv1d(in_channels, c_h, kernel_size=1)
        self.first_conv_layers = nn.ModuleList(
            [nn.Conv1d(c_h, c_h, kernel_size=kernel_size) for _ in range(n_conv_blocks)]
        )
        self.second_conv_layers = nn.ModuleList(
            [nn.Conv1d(c_h, c_h, kernel_size=kernel_size, stride=sub) for sub, _ in zip(subsample, range(n_conv_blocks))]
        )
        self.pooling_layer = nn.AdaptiveAvgPool1d(1)
        self.first_dense_layers = nn.ModuleList([nn.Linear(c_h, c_h) for _ in range(n_dense_blocks)])
        self.second_dense_layers = nn.ModuleList([nn.Linear(c_h, c_h) for _ in range(n_dense_blocks)])
        self.output_layer = nn.Linear(c_h, c_out)
        self.dropout_layer = nn.Dropout(p=dropout_rate)

    def conv_blocks(self, inp: Tensor) -> Tensor:
        out = inp
        for l in range(self.n_conv_blocks):
            y = pad_layer(out, self.first_conv_layers[l])
            y = self.act(y)
            y = self.dropout_layer(y)
            y = pad_layer(y, self.second_conv_layers[l])
            y = self.act(y)
            y = self.dropout_layer(y)
            if self.subsample[l] > 1:
                out = F.avg_pool1d(out, kernel_size=self.subsample[l], ceil_mode=True)
            out = y + out
        return out

    def dense_blocks(self, inp: Tensor) -> Tensor:
        out = inp
        for l in range(self.n_dense_blocks):
            y = self.first_dense_layers[l](out)
            y = self.act(y)
            y = self.dropout_layer(y)
            y = self.second_dense_layers[l](y)
            y = self.act(y)
            y = self.dropout_layer(y)
            out = y + out
        return out

    def forward(self, x: Tensor) -> Tensor:
        out = conv_bank(x, self.conv_bank, act=self.act)
        out = pad_layer(out, self.in_conv_layer)
        out = self.act(out)
        out = self.conv_blocks(out)
        out = self.pooling_layer(out).squeeze(-1)
        out = self.dense_blocks(out)
        return self.output_layer(out)


class Decoder(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_cond: int,
        c_h: int,
        c_out: int,
        kernel_size: int,
        n_conv_blocks: int,
        upsample: List[int],
        act: str,
        sn: bool,
        dropout_rate: float,
    ):
        super().__init__()
        self.n_conv_blocks = n_conv_blocks
        self.upsample = upsample
        self.act = get_act(act)
        f = spectral_norm if sn else (lambda x: x)
        self.in_conv_layer = f(nn.Conv1d(c_in, c_h, kernel_size=1))
        self.first_conv_layers = nn.ModuleList(
            [f(nn.Conv1d(c_h, c_h, kernel_size=kernel_size)) for _ in range(n_conv_blocks)]
        )
        self.second_conv_layers = nn.ModuleList(
            [f(nn.Conv1d(c_h, c_h * up, kernel_size=kernel_size)) for _, up in zip(range(n_conv_blocks), self.upsample)]
        )
        self.norm_layer = nn.InstanceNorm1d(c_h, affine=False)
        self.conv_affine_layers = nn.ModuleList([f(nn.Linear(c_cond, c_h * 2)) for _ in range(n_conv_blocks * 2)])
        self.out_conv_layer = f(nn.Conv1d(c_h, c_out, kernel_size=1))
        self.dropout_layer = nn.Dropout(p=dropout_rate)

    def forward(self, z: Tensor, cond: Tensor) -> Tensor:
        out = pad_layer(z, self.in_conv_layer)
        out = self.norm_layer(out)
        out = self.act(out)
        out = self.dropout_layer(out)
        for l in range(self.n_conv_blocks):
            y = pad_layer(out, self.first_conv_layers[l])
            y = self.norm_layer(y)
            y = append_cond(y, self.conv_affine_layers[l * 2](cond))
            y = self.act(y)
            y = self.dropout_layer(y)
            y = pad_layer(y, self.second_conv_layers[l])
            if self.upsample[l] > 1:
                y = pixel_shuffle_1d(y, scale_factor=self.upsample[l])
            y = self.norm_layer(y)
            y = append_cond(y, self.conv_affine_layers[l * 2 + 1](cond))
            y = self.act(y)
            y = self.dropout_layer(y)
            if self.upsample[l] > 1:
                out = y + upsample(out, scale_factor=self.upsample[l])
            else:
                out = y + out
        return pad_layer(out, self.out_conv_layer)


class AdaInVC(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        self.content_encoder = ContentEncoder(**config["ContentEncoder"])
        self.speaker_encoder = SpeakerEncoder(**config["SpeakerEncoder"])
        self.decoder = Decoder(**config["Decoder"])

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, log_sigma = self.content_encoder(x)
        emb = self.speaker_encoder(x)
        eps = log_sigma.new(*log_sigma.size()).normal_(0, 1)
        dec = self.decoder(mu + torch.exp(log_sigma / 2) * eps, emb)
        return mu, log_sigma, emb, dec

    def inference(self, src: Tensor, tgt: Tensor) -> Tensor:
        """src: content utterance u, tgt: speaker utterance x -> converted mel F(x, u)."""
        mu, _ = self.content_encoder(src)
        emb = self.speaker_encoder(tgt)
        return self.decoder(mu, emb)


# ---------- Modern librosa (>=0.10) compatible mel/wav transforms ----------

def inv_mel_matrix(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    m = librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels)
    p = np.matmul(m, m.T)
    d = [1.0 / x if np.abs(x) > 1e-8 else x for x in np.sum(p, axis=0)]
    return np.matmul(m.T, np.diag(d))


def griffin_lim(
    spect: np.ndarray,
    hop_length: int,
    win_length: int,
    n_fft: int,
    n_iter: int = 100,
) -> np.ndarray:
    X_best = copy.deepcopy(spect)
    for _ in range(n_iter):
        X_t = librosa.istft(X_best, hop_length=hop_length, win_length=win_length, window="hann")
        est = librosa.stft(X_t, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        phase = est / np.maximum(1e-8, np.abs(est))
        X_best = spect * phase
    X_t = librosa.istft(X_best, hop_length=hop_length, win_length=win_length, window="hann")
    return np.real(X_t)


def wav_to_mel(
    wav: np.ndarray,
    sample_rate: int,
    preemph: float,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    ref_db: float,
    max_db: float,
    top_db: float,
    trim: bool = True,
) -> np.ndarray:
    if trim:
        wav, _ = librosa.effects.trim(wav, top_db=top_db)
    if len(wav) < n_fft:
        wav = np.pad(wav, (0, n_fft - len(wav)))
    wav = np.append(wav[0], wav[1:] - preemph * wav[:-1])
    linear = librosa.stft(y=wav, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    mag = np.abs(linear)
    mel_basis = librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel = np.dot(mel_basis, mag)
    mel = 20.0 * np.log10(np.maximum(1e-5, mel))
    mel = np.clip((mel - ref_db + max_db) / max_db, 1e-8, 1.0)
    return mel.T.astype(np.float32)


def file2mel(audio_path: str, sample_rate: int, **kwargs) -> np.ndarray:
    wav, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    return wav_to_mel(wav, sample_rate=sample_rate, **kwargs)


def mel2wav(
    mel: np.ndarray,
    sample_rate: int,
    preemph: float,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    ref_db: float,
    max_db: float,
    top_db: float = 15.0,
    n_iter: int = 100,
) -> np.ndarray:
    mel = mel.T
    mel = (np.clip(mel, 0.0, 1.0) * max_db) - max_db + ref_db
    mel = np.power(10.0, mel * 0.05)
    inv_mat = inv_mel_matrix(sample_rate, n_fft, n_mels)
    mag = np.dot(inv_mat, mel)
    wav = griffin_lim(mag, hop_length=hop_length, win_length=win_length, n_fft=n_fft, n_iter=n_iter)
    wav = lfilter([1.0], [1.0, -preemph], wav)
    return wav.astype(np.float32)


class AdaInVCWrapper:
    """High-level wrapper for white-box AdaIN-VC inference & mel/wav utilities."""

    def __init__(self, model_dir: str, device: Optional[str] = None):
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        attr_path = os.path.join(model_dir, "attr.pkl")
        cfg_path = os.path.join(model_dir, "config.yaml")
        ckpt_path = os.path.join(model_dir, "model.ckpt")

        with open(attr_path, "rb") as f:
            self.attr = pickle.load(f)
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.preprocess_cfg = self.config["preprocess"]
        self.sample_rate = int(self.preprocess_cfg["sample_rate"])

        self.model = AdaInVC(self.config["model"]).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def normalize(self, mel: np.ndarray) -> np.ndarray:
        return (mel - self.attr["mean"]) / self.attr["std"]

    def denormalize(self, mel: np.ndarray) -> np.ndarray:
        return mel * self.attr["std"] + self.attr["mean"]

    def file_to_mel_tensor(self, audio_path: str, trim: bool = True) -> Tensor:
        mel = file2mel(audio_path, trim=trim, **self.preprocess_cfg)
        mel = self.normalize(mel)
        return torch.from_numpy(mel).T.unsqueeze(0).to(self.device)  # [1, C, T]

    def wav_to_mel_tensor(self, wav: np.ndarray, sr: int, trim: bool = True) -> Tensor:
        if sr != self.sample_rate:
            wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=self.sample_rate)
        mel = wav_to_mel(wav, trim=trim, **self.preprocess_cfg)
        mel = self.normalize(mel)
        return torch.from_numpy(mel).T.unsqueeze(0).to(self.device)

    def mel_tensor_to_wav(self, mel_tensor: Tensor, griffin_lim_iters: int = 100) -> np.ndarray:
        mel_np = mel_tensor.detach().squeeze(0).T.cpu().numpy()
        mel_np = self.denormalize(mel_np)
        return mel2wav(mel_np, n_iter=griffin_lim_iters, **self.preprocess_cfg)

    def save_mel_as_wav(self, mel_tensor: Tensor, out_path: str, griffin_lim_iters: int = 100) -> np.ndarray:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        wav = self.mel_tensor_to_wav(mel_tensor, griffin_lim_iters=griffin_lim_iters)
        sf.write(out_path, wav, self.sample_rate)
        return wav

    @torch.no_grad()
    def convert_mels(self, content_mel: Tensor, speaker_mel: Tensor) -> Tensor:
        """Convert content_mel (u) to speaker_mel (x)'s timbre."""
        return self.model.inference(content_mel, speaker_mel)

    @torch.no_grad()
    def convert_files(self, content_path: str, speaker_path: str, out_path: Optional[str] = None) -> np.ndarray:
        u_mel = self.file_to_mel_tensor(content_path)
        x_mel = self.file_to_mel_tensor(speaker_path)
        out_mel = self.convert_mels(u_mel, x_mel)
        if out_path is not None:
            return self.save_mel_as_wav(out_mel, out_path)
        return self.mel_tensor_to_wav(out_mel)
