"""Latent Audio Watermarking 推理。结构按公开检查点的网络尺寸实现。"""
from functools import lru_cache
from pathlib import Path
import io
import math
import subprocess

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parent / "weights"
RATE = 24000
BLOCK = RATE * 3
CONDITIONS = {"clean":"不重编码", "ec24":"EnCodec 24 kbps", "ec12":"EnCodec 12 kbps",
              "ec6":"EnCodec 6 kbps", "ec3":"EnCodec 3 kbps", "ec1.5":"EnCodec 1.5 kbps",
              "ec24x3":"EnCodec 24 kbps × 3", "mp3":"MP3 32 kbps"}


class Residual(nn.Module):
    def __init__(self, src, dst, step):
        super().__init__()
        self.conv1 = nn.Conv1d(src, dst, 3, step, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(dst)
        self.conv2 = nn.Conv1d(dst, dst, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(dst)
        self.skip = (nn.Identity() if src == dst and step == 1 else nn.Sequential(
            nn.Conv1d(src, dst, 1, step, bias=False), nn.BatchNorm1d(dst)))

    def forward(self, x):
        branch = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.skip(x) + self.bn2(self.conv2(branch)))


class Reader(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, channels[0], 7, 2, 3, bias=False),
                                  nn.BatchNorm1d(channels[0]), nn.ReLU())
        stages = []
        prev = channels[0]
        for i, width in enumerate(channels):
            stages.append(nn.Sequential(Residual(prev, width, 2 if i else 1),
                                        Residual(width, width, 1)))
            prev = width
        self.backbone = nn.Sequential(*stages)
        self.head = nn.Linear(prev, 16)

    def forward(self, x):
        features = self.backbone(self.stem(x)).mean(-1)
        return features, self.head(features)


class LatentMark(nn.Module):
    def __init__(self):
        super().__init__()
        from encodec import EncodecModel
        self.codec = EncodecModel.encodec_model_24khz(repository=WEIGHTS)
        ckpt = torch.load(WEIGHTS / "model.pt", weights_only=True, map_location="cpu")
        cfg = ckpt["config"]["model"]
        grid = cfg["embedder"]["temporal_grid"]
        self.grid = grid["base_length"]
        h = grid["hidden_dim"]
        self.embedder = nn.Module()
        self.embedder.alpha = nn.Parameter(torch.ones(()))
        self.embedder.backbone = nn.Sequential(nn.Linear(16, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(), nn.Linear(h, 128 * self.grid))
        self.embedder.load_state_dict(ckpt["embedder"], strict=True)
        self.reader = Reader(cfg["extractor"]["resnet1d"]["channels"])
        self.reader.load_state_dict(ckpt["extractor"], strict=True)
        ck = torch.load(WEIGHTS / "detector.pt", map_location="cpu", weights_only=True)
        self.detector = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
                                      nn.Dropout(0.03), nn.Linear(128, 1))
        self.detector.load_state_dict(ck["detector_head"], strict=True)
        self.threshold = float(ck["validation_threshold"])

    def embed(self, x, bits):
        """3 秒对应 225 帧。长音频让扰动周期重复，编解码器保持上下文。"""
        z = self.codec.encoder(x)
        grid = self.embedder.backbone(bits.float()).reshape(len(x), 128, self.grid)
        n = min(z.shape[-1], 225)
        delta = F.interpolate(grid, size=n, mode="linear", align_corners=False)
        delta = delta.repeat(1, 1, math.ceil(z.shape[-1]/n))[..., :z.shape[-1]]
        y = self.codec.decoder(z + self.embedder.alpha * delta)
        return y[..., :x.shape[-1]].clamp(-1, 1)

    def read(self, x):
        """完整 3 秒窗逐窗读出。短于该长度时整段读，较长语音的尾零头不参与投票。"""
        b, _, length = x.shape
        size = min(length, BLOCK)
        windows = x.unfold(-1, size, size).reshape(-1, 1, size)
        feat, logits = self.reader(windows)
        scores = torch.sigmoid(self.detector(feat)).reshape(b, -1)
        return scores, logits.reshape(b, -1, 16)

    def transcode(self, x, name):
        """EnCodec 用带残差向量量化的完整编解码过程。"""
        if name == "clean":
            return x
        if name == "mp3":
            data = np.stack([mp3_roundtrip(row[0]) for row in x.cpu().numpy()])
            return torch.as_tensor(data, device=x.device).unsqueeze(1)
        if name not in CONDITIONS:
            raise ValueError("未知重编码条件")
        bandwidth = float(name[2:].split("x")[0])
        prev = self.codec.bandwidth
        self.codec.set_target_bandwidth(bandwidth)
        try:
            for _ in range(3 if name.endswith("x3") else 1):
                x = self.codec.decode(self.codec.encode(x))[..., :x.shape[-1]]
            return x.clamp(-1, 1)
        finally:
            self.codec.bandwidth = prev


def mp3_roundtrip(samples):
    # 仅向 FFmpeg 传递已解码的等长浮点采样，不接受路径、URL 或额外参数。
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
           "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
           "-c:a", "libmp3lame", "-b:a", "32k", "-f", "mp3", "pipe:1"]
    mp3 = subprocess.run(cmd, input=samples.astype("<f4").tobytes(), capture_output=True,
                         check=True, timeout=20, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    out, _ = sf.read(io.BytesIO(mp3.stdout), dtype="float32")
    # 非可寻址 MP3 管道不带 gapless 长度信息，按相关性对齐编解码延时。
    from scipy.signal import correlate
    offset = int(correlate(out, samples, mode="valid", method="fft").argmax()) if len(out) > len(samples) else 0
    out = out[offset:offset+len(samples)]
    return np.pad(out, (0, len(samples) - len(out))).clip(-1, 1)


def pcm16(x):
    """先执行实际交付 WAV 的量化，再计算检出与解码指标。"""
    return (x * 32768).round().clamp(-32768, 32767) / 32768


def decode(scores, logits, threshold):
    """所有完整窗平均检测分数和逐位 logit。单窗时即原论文判决。"""
    score = scores.mean(dim=1)
    return score, score > threshold, logits.mean(dim=1) > 0


@lru_cache(maxsize=1)
def load_model(device):
    return LatentMark().to(device).requires_grad_(False).eval()
