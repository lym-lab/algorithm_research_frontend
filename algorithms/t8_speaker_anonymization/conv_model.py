# -*- coding: utf-8 -*-
"""T8 论文 §2.2 WavLM Conversion 模型：FastSpeech2 风格 enc4/dec6、hidden 512；
输入/输出为 WavLM-Large 第 6 层 1024 维特征（与 kNN-VC / prematched HiFi-GAN 同一特征空间）。

可选模块：
- 离散头：预测特征与 k-means 质心的余弦相似度作为 logits（+ blank 类），配合 CTC loss；
- 对抗说话人：ECAPA-TDNN on WavLM 特征，通过梯度反转层(Grl) 让转换器隐藏源说话人。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEncoding(nn.Module):
    def __init__(self, d_model, max_len=6000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe[None], persistent=False)  # (1, L, D)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class WavLMConv(nn.Module):
    def __init__(self, feat_dim=1024, d_model=512, enc_layers=4, dec_layers=6, nhead=8,
                 dim_ff=1024, dropout=0.1, n_clusters=None, ctc_scale=10.0):
        super().__init__()
        self.cfg = dict(feat_dim=feat_dim, d_model=d_model, enc_layers=enc_layers, dec_layers=dec_layers,
                        nhead=nhead, dim_ff=dim_ff, dropout=dropout, n_clusters=n_clusters, ctc_scale=ctc_scale)
        self.in_proj = nn.Linear(feat_dim, d_model)
        self.pos = SinusoidalPosEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers)
        # FastSpeech2 风格解码器：直接以 encoder 输出作为输入做自注意力（带残差），
        # 而不是用单个可学习 query 去 cross-attend（后者优化很慢，会卡在 L1~0.6）。
        dec_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(dec_layer, dec_layers)
        self.out_proj = nn.Linear(d_model, feat_dim)
        if n_clusters is not None:
            self.register_buffer('centroids', torch.zeros(n_clusters, feat_dim))
        else:
            self.register_buffer('centroids', torch.zeros(0, feat_dim))
        self.blank_logit = nn.Parameter(torch.zeros(1, 1, 1))

    def set_centroids(self, centroids):
        assert centroids.shape == self.centroids.shape, (centroids.shape, self.centroids.shape)
        self.centroids.copy_(centroids.float())

    def encode(self, src):
        return self.encoder(self.pos(self.in_proj(src)))

    def decode(self, mem, T):
        h = self.decoder(self.pos(mem))
        return self.out_proj(h)

    def forward(self, src, return_logits=False):
        """src (B,T,1024) -> pred (B,T,1024), logits (B,T,K+1) 若需要常可返回。"""
        mem = self.encode(src)
        pred = self.decode(mem, src.size(1))
        if self.centroids.size(0) == 0:
            return pred, None
        pn = F.normalize(pred, dim=-1)
        cn = F.normalize(self.centroids.to(pred.dtype), dim=-1)
        cos = torch.einsum('btd,kd->btk', pn, cn) * float(self.cfg['ctc_scale'])
        blank = self.blank_logit.expand(src.size(0), src.size(1), 1)
        logits = torch.cat([cos, blank], dim=-1)  # blank 在最后一类 K
        return pred, logits


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, float(lambd))


class WavLMSpeakerID(nn.Module):
    """ECAPA-TDNN 变体，输入为 WavLM 1024 维帧特征（T8 论文 §2.2.2 的 speaker-ID 系统）。"""

    def __init__(self, feat_dim=1024, emb_dim=192, n_spk=247):
        super().__init__()
        try:
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
            self.ecapa = ECAPA_TDNN(input_size=feat_dim, channels=[256, 256, 256, 256, 768],
                                    kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                                    attention_channels=64, lin_neurons=emb_dim)
        except Exception:
            self.ecapa = None
        if self.ecapa is None:
            self.conv = nn.Sequential(
                nn.Conv1d(feat_dim, 512, 5, padding=2), nn.BatchNorm1d(512), nn.ReLU(),
                nn.Conv1d(512, 512, 3, padding=2, dilation=2), nn.BatchNorm1d(512), nn.ReLU(),
                nn.Conv1d(512, 512, 3, padding=3, dilation=3), nn.BatchNorm1d(512), nn.ReLU(),
            )
            self.fc = nn.Linear(1024, emb_dim)
        self.classifier = nn.Linear(emb_dim, n_spk)

    def embed(self, x):
        """x: (B,T,feat_dim) WavLM 特征 -> (B, emb_dim)"""
        if self.ecapa is not None:
            e = self.ecapa(x)  # speechbrain ECAPA 接受 (B,T,C)
            return e.squeeze(1) if e.dim() == 3 else e
        h = self.conv(x.transpose(1, 2)).mean(-1)
        st = self.conv(x.transpose(1, 2)).std(-1)
        return F.normalize(self.fc(torch.cat([h, st], -1)), dim=-1)

    def forward(self, x, lambd=1.0, use_grl=True):
        xin = grad_reverse(x, lambd) if use_grl else x
        emb = self.embed(xin)
        return self.classifier(emb), emb
