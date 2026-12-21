"""F0 估计器攻击头(Round A:毁旋律)——基于 torchcrepe。

思路:SVC 歌声转换的旋律由 F0 轨道驱动;F0 估计器(小 CNN)远比内容编码器脆弱,
且人耳对基频微扰不敏感(基频 70-450Hz,JND 约 5-10 音分)。
损失 = 最大化 CREPE 音高后验熵(后验越平,F0 估计越不确定),无需 F0 真值。
纯 torch 可微;权重首次运行从 GitHub Releases 拉取(服务器直连可用)。
"""
import torch
import torch.nn as nn
import torchaudio.functional as AF
import torchcrepe

SR_IN = 16000
WINDOW = 1024  # torchcrepe 窗长


class CrepeF0AttackHead(nn.Module):
    """forward(wav, sr=44100) -> 标量损失(熵的负值;最小化=熵最大化=F0 混乱)。"""

    def __init__(self, capacity: str = "tiny",
                 device="cuda" if torch.cuda.is_available() else "cpu",
                 hop_length: int = 320):
        super().__init__()
        torchcrepe.load.model(device, capacity)   # 触发权重下载
        self.capacity = capacity
        self.device = device
        self.hop_length = hop_length

    def forward(self, wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav16 = AF.resample(wav, sr, SR_IN).to(self.device).squeeze(0)
        frames = wav16.unfold(0, WINDOW, self.hop_length)            # (F, 1024)
        if frames.shape[0] == 0:
            return torch.zeros((), device=self.device)
        frames = (frames - frames.mean(dim=1, keepdim=True)) / \
            (frames.std(dim=1, keepdim=True) + 1e-5)                 # 逐帧归一化
        logits = torchcrepe.infer(frames, model=self.capacity,
                                  device=self.device, embed=False)   # (F, 360)
        posterior = torch.softmax(logits, dim=-1)
        entropy = -(posterior * torch.log(posterior.clamp(min=1e-9))).sum(-1).mean()
        return -entropy

    @torch.no_grad()
    def f0_cents(self, wav: torch.Tensor, sr: int = 44100):
        """评测用:逐帧 F0(音分)与周期性置信度。"""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav16 = AF.resample(wav, sr, SR_IN).to(self.device)
        pitch, periodicity = torchcrepe.predict(
            wav16, SR_IN, hop_length=self.hop_length, fmin=50,
            model=self.capacity, batch_size=512,
            device=self.device, return_periodicity=True)
        cents = 1200.0 * torch.log2(pitch.clamp(min=1e-6))
        return cents, periodicity
