"""说话人身份相似度 SIS(论文 Eq.15)。

C-SIS = cos(f(y_raw), f(y_adv)),f 为说话人嵌入提取器。
后端可插拔:默认 speechbrain ResNetSE(spkrec-resnet-voxceleb,16kHz),
CAM++(modelscope)留接口后补。输入任意采样率,内部重采样到后端所需。
"""
import torch
import torch.nn.functional as F

sr_glob = 44100


class ToySpeakerEncoder(torch.nn.Module):
    """玩具后端:仅供单元测试,结构上模拟'同一说话人→相近嵌入'。"""

    def __init__(self, dim=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.codebook = torch.nn.Parameter(torch.randn(4, dim, generator=g), requires_grad=False)
        self.conv = torch.nn.Conv1d(1, dim, 65, stride=32, padding=32)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # (B, samples) -> (B, dim)
        feat = self.conv(wav.unsqueeze(1)).mean(dim=2)
        return F.normalize(feat, dim=1)


class SISMetric:
    """SIS 计算器。backend: 'resnetse' | 'toy' | 任意实现 forward(wav)->emb 的对象。"""

    def __init__(self, backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu",
                 cache_dir="checkpoints/spk_resnetse"):
        self.device = device
        if backend == "resnetse":
            import os
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from speechbrain.inference.speaker import EncoderClassifier
            self.encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-resnet-voxceleb",
                savedir=cache_dir,
                run_opts={"device": device})
            self.sr_in = 16000
        elif backend == "toy":
            self.encoder = ToySpeakerEncoder().to(device)
            self.sr_in = 16000
        else:
            self.encoder = backend  # 自定义对象
            self.sr_in = getattr(backend, "sr_in", 16000)

    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.sr_in:
            return wav
        import torchaudio.functional as AF
        return AF.resample(wav, sr, self.sr_in)

    @torch.no_grad()
    def embed(self, wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
        """wav: (B, samples) 或 (samples,)。返回归一化嵌入 (B, D)。"""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = self._resample(wav, sr).to(self.device)
        emb = self.encoder.encode_batch(wav) if hasattr(self.encoder, "encode_batch") \
            else self.encoder(wav)
        if emb.dim() == 3:          # speechbrain 返回 (B, 1, D)
            emb = emb.squeeze(1)
        return F.normalize(emb, dim=1)

    def sis(self, wav_a: torch.Tensor, wav_b: torch.Tensor, sr: int = 44100) -> torch.Tensor:
        """Eq.(15):两音频嵌入的余弦相似度,越高越像同一人。返回 (B,)。"""
        return (self.embed(wav_a, sr) * self.embed(wav_b, sr)).sum(dim=1)

    @torch.no_grad()
    def embed_path(self, path) -> torch.Tensor:
        """从文件读音频并求嵌入 (1, D)。"""
        import soundfile as sf
        import torchaudio.functional as AF
        import torch as _t
        wav, s = sf.read(path, dtype="float32")
        wav = _t.from_numpy(wav.T.mean(axis=0) if wav.ndim > 1 else wav).unsqueeze(0)
        if s != sr_glob:
            wav = AF.resample(wav, s, sr_glob)
        return self.embed(wav, sr_glob)
