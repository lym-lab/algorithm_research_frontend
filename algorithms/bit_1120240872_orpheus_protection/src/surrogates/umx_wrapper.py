"""Open-Unmix(UMX-L)第二代理(Round E:架构级集成)。

与 BSRNN(Transformer+带分割)异构的 LSTM 分离架构;权重经 HF(sigsep/umxl,
走 hf-mirror)。Separator 纯 torch 可微;forward 波形进波形出。
接口与 BSRNNSurrogate 一致:forward(x) -> (mask, (voc, acc));mask 恒 None
(UMX 不暴露显式 mask,优化循环将自动跳过 L_MM 仅用波形级损失)。
"""
import torch
import torch.nn as nn


class UMXSurrogate(nn.Module):
    def __init__(self, device="cuda", model="umxl"):
        super().__init__()
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from openunmix import utils
        self.sep = utils.load_separator(
            model, targets=["vocals"], residual=True, niter=0,
            wiener_win_len=None, device=device, pretrained=True).eval()
        for p in self.sep.parameters():
            p.requires_grad_(False)
        self.sr = 44100
        self.device = device

    def forward(self, x: torch.Tensor):
        """x: (B, N) 单声道 → (None, (voc, acc)),均 (B, N)。"""
        B, N = x.shape
        stereo = x.unsqueeze(1).expand(-1, 2, -1).contiguous()      # (B, 2, N)
        out = self.sep(stereo)                                      # (B, S, 2, N)
        voc = out[:, 0].mean(dim=1)                                 # 声道平均回单声道
        acc = out[:, 1].mean(dim=1) if out.shape[1] > 1 else x - voc
        return None, (voc[..., :N], acc[..., :N])
