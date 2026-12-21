"""Whisper 内容编码器适配器(L_ID 集成的内容类成员)。

Seed-VC 的前端是 Whisper 内容特征——此前集成只有说话人/SSL 编码器,攻击不到内容表征。
此适配器:44.1k 波形 → 可微 Whisper mel(80 bins,hop160)→ whisper-small 编码器
最后层隐状态时间平均 → L2 归一化。全程可微,权重走 hf-mirror 缓存。
"""
import torch
import torch.nn as nn
import torchaudio.functional as AF
import torchaudio.transforms as T

SR_IN = 16000


class WhisperContentEncoder(nn.Module):
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__()
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from transformers import WhisperModel
        full = WhisperModel.from_pretrained("openai/whisper-small")
        self.model = full.encoder.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        # Whisper mel:n_fft=400(25ms), hop=160(10ms), 80 bins
        self.mel = T.MelSpectrogram(
            sample_rate=SR_IN, n_fft=400, hop_length=160, n_mels=80,
            power=2.0, center=True).to(device)

    def _whisper_mel(self, wav16: torch.Tensor) -> torch.Tensor:
        m = self.mel(wav16)                          # (B, 80, T)
        logm = torch.log10(m.clamp(min=1e-10))
        mx = logm.max(dim=1, keepdim=True).values
        logm = torch.maximum(logm, mx - 8.0)
        return (logm + 4.0) / 4.0                    # Whisper 归一化

    def forward(self, wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = AF.resample(wav, sr, SR_IN).to(self.device)
        mel = self._whisper_mel(wav)
        T = mel.shape[-1]
        if T < 3000:                                  # Whisper 固定要求 3000 帧
            mel = torch.nn.functional.pad(mel, (0, 3000 - T))
        else:
            mel = mel[:, :, :3000]
        hidden = self.model(input_features=mel).last_hidden_state
        emb = hidden.mean(dim=1)
        return torch.nn.functional.normalize(emb, dim=1)
