"""torchaudio SSL 编码器适配器(HuBERT / WavLM),用于 L_ID 的异构编码器集成。

输入 (B, samples)@44.1kHz → 重采样 16k → SSL 最后一层特征时间平均 → L2 归一化 (B, D)。
全程可微。权重经 torch.hub 从 download.pytorch.org 拉取(该网络直连快)。
"""
import torch
import torch.nn as nn
import torchaudio.functional as AF
import torchaudio.pipelines as pipelines

SR_IN = 16000


class TorchaudioSSLEncoder(nn.Module):
    NAMES = {
        "hubert_base": "HUBERT_BASE",
        "wavlm_base": "WAVLM_BASE",
        "wav2vec2_base": "WAV2VEC2_BASE",
    }

    def __init__(self, name: str = "hubert_base",
                 device="cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__()
        bundle = getattr(pipelines, self.NAMES[name])
        self.model = bundle.get_model().to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.name = name

    def forward(self, wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = AF.resample(wav, sr, SR_IN).to(self.device)
        feats, _ = self.model.extract_features(wav)
        emb = feats[-1].mean(dim=1)                     # (B, D) 时间平均
        return torch.nn.functional.normalize(emb, dim=1)
