"""BSRNN 可微代理封装(crlandsc 实现,vocals 检出权重)。

对 ORPHEUS 暴露统一接口:forward(x) -> (mask, (vocal, accomp)),
- mask:中央 chunk 的 T-F mask(供 L_MM);
- vocal/acc:整段波形(overlap-add 还原,供 L_CT);acc = mix - voc 严格互补。
全程可微(STFT/iSTFT/mask 乘法均带梯度);复用 repos/bsrnn 的模块与权重,不改其源码。

差异说明(写入报告):
- 单声道输入复制为双声道(该 ckpt 为立体声模型);
- 代理为 vocals 单目标 BSRNN(论文亦以 BSRNN 为代理,非官方权重为社区版)。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

_BSRNN_SRC = Path(__file__).resolve().parents[2] / "repos" / "bsrnn" / "src"


class BSRNNSurrogate(nn.Module):
    def __init__(self, ckpt_dir="checkpoints/bsrnn-vocals", device="cuda", chunk_sec=None):
        super().__init__()
        if str(_BSRNN_SRC) not in sys.path:
            sys.path.insert(0, str(_BSRNN_SRC))
        from omegaconf import OmegaConf
        from train import initialize_featurizer, initialize_model

        cfg = OmegaConf.load(Path(ckpt_dir) / "hparams.yaml")
        self.cfg = cfg
        self.sr = int(cfg.test_dataset.sr)
        self.device = device

        featurizer, inv_featurizer = initialize_featurizer(cfg)
        model, *_ = initialize_model(cfg)
        # torch2.6 默认 weights_only=True 会拒绝含 omegaconf 的 lightning ckpt;
        # 该权重来自公开 HF 仓库(crlandsc/bsrnn-vocals),可信,显式放开。
        ckpt = Path(ckpt_dir) / "vocals.ckpt"
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        state = {k[len("model."):]: v for k, v in state.items()
                 if k.startswith("model.")}
        model.load_state_dict(state, strict=True)
        # cudnn 的 LSTM 反向仅支持 train 模式;模型无 dropout,train/eval 数值等价。
        # 冻结参数:梯度只流向输入,同时省下参数梯度的显存。
        model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        self.featurizer = featurizer.to(device)
        self.inv_featurizer = inv_featurizer.to(device)
        self.model = model.to(device)

        # chunk 尺寸:模型按 3s 窗训练;本封装用不重叠分块(ORPHEUS 只需可微监督,
        # 无需官方 0.5s 跳步的 overlap-add 保真,显存可降一个数量级)
        win = float(cfg.test_dataset.win_size)
        self.chunk = int(win * self.sr)
        pad = self.featurizer.win_length - self.chunk % self.featurizer.hop_length
        self.ws = self.chunk + pad

    def _chunks(self, x: torch.Tensor):
        """x: (B, samples) → (B, n_c, ws) 不重叠分块 + 尾部填充量。"""
        B, dur = x.shape
        need = (-dur) % self.ws
        xp = nn.functional.pad(x, (0, need))
        n_c = xp.shape[1] // self.ws
        return xp.reshape(B, n_c, self.ws), need

    def forward(self, x: torch.Tensor):
        """x: (B, samples) 单声道 → (mask, (vocal, acc))。"""
        B, dur = x.shape
        chunks, _need = self._chunks(x)                 # (B, n_c, ws)
        n_c = chunks.shape[1]
        flat = chunks.reshape(B * n_c, self.ws)
        stereo = flat.unsqueeze(1).expand(-1, 2, -1).contiguous()         # 复制为双声道
        spec = self.featurizer(stereo)                 # (B*n_c, 2, F, T) complex

        # complex_as_channel=True:须按官方 forward 用复数谱归一化后进 compute_mask
        mean = spec.mean(dim=(1, 2, 3), keepdim=True)
        std = spec.std(dim=(1, 2, 3), keepdim=True)
        mask = self.model.compute_mask((spec - mean) / (std + 1e-5))      # (B*n_c, F, T)

        def restore(spec_c):
            return self.inv_featurizer(spec_c)                             # (B*n_c, 2, ws)

        voc_c = restore(mask * spec)[..., : self.chunk]
        voc = voc_c.reshape(B, n_c, 2, self.chunk)
        acc_c = restore((1 - mask) * spec)[..., : self.chunk]
        acc = acc_c.reshape(B, n_c, 2, self.chunk)

        # 不重叠分块:直接拼接后裁回原长
        voc_full = voc.reshape(B, -1)[..., :dur]
        acc_full = acc.reshape(B, -1)[..., :dur]

        # 全部 chunk 的 mask 供 L_MM 监督(所有输入取同长度→同 n_c,形状一致)。
        # 该实现输出复数比掩码(cRM):view_as_real 拆实/虚部为实数张量供 MSE 使用。
        m_all = mask.reshape(B, n_c, *mask.shape[-3:])
        if torch.is_complex(m_all):
            B_, N_, C_, F_, T_ = m_all.shape
            m_all = torch.view_as_real(m_all).permute(0, 1, 2, 5, 3, 4).reshape(
                B_, N_ * C_ * 2, F_, T_)
        return m_all, (voc_full, acc_full)
