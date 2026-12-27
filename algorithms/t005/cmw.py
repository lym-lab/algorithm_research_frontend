import os


from pathlib import Path
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pack_frames(frames):
    even, odd = frames[:, :, ::2] / 2, frames[:, :, 1::2] / 2
    a, b = even[..., ::2], odd[..., ::2]
    c, d = even[..., 1::2], odd[..., 1::2]
    bands = (a + b + c + d, -a - b + c + d, -a + b - c + d, a - b - c + d)
    return torch.cat(bands, 1).reshape(-1, 48, 64, 64)


def unpack_frames(features):
    bands = features.reshape(-1, 12, 128, 128)
    a, b, c, d = (part / 2 for part in bands.chunk(4, dim=1))
    image = bands.new_empty((len(features), 3, 256, 256))
    image[:, :, ::2, ::2] = a - b - c + d
    image[:, :, 1::2, ::2] = a - b + c - d
    image[:, :, ::2, 1::2] = a + b - c - d
    image[:, :, 1::2, 1::2] = a + b + c + d
    return image


def pack_audio(chunks):
    spec = torch.stft(
        F.pad(chunks, (0, 256)),
        n_fft=510,
        hop_length=128,
        window=torch.hann_window(510, device=chunks.device),
        return_complex=True,
    )

    grid = torch.view_as_real(spec).contiguous().view(-1, 64, 64, 1)
    return grid.permute(0, 3, 1, 2).contiguous()


def unpack_audio(features):
    coeff = features.contiguous().view(-1, 256, 8, 2)
    wave = torch.istft(
        torch.view_as_complex(coeff),
        n_fft=510,
        hop_length=128,
        window=torch.hann_window(510, device=features.device),
    )
    return wave[:, :640]


class DenseMap(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        for idx in range(5):
            size = out_channels if idx == 4 else 8
            layer = nn.Conv2d(in_channels + 8 * idx, size, 3, padding=1)
            setattr(self, f"conv{idx + 1}", layer)

    def forward(self, value):
        for layer in (self.conv1, self.conv2, self.conv3, self.conv4):
            branch = F.leaky_relu(layer(value), 0.2)
            value = torch.cat((value, branch), dim=1)
        return self.conv5(value)


class Coupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.F = DenseMap(1, 48)
        self.G = DenseMap(48, 1)
        self.H = DenseMap(48, 1)

    def scale(self, image):
        return torch.exp(2 * (torch.sigmoid(self.H(image)) - 0.5))

    def forward(self, image, audio):
        image = image + self.F(audio)
        return image, self.scale(image) * audio + self.G(image)

    def inverse(self, image, latent):
        audio = (latent - self.G(image)) / self.scale(image)
        return image - self.F(audio), audio


class LatentResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 1, 3, padding=1)
        self.conv2 = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.leaky_relu(self.conv1(x), 0.2))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.irn = nn.Module()
        self.irn.operations = nn.ModuleList(Coupling() for _ in range(6))
        self.pm = nn.Module()
        self.pm.conv_in = nn.Conv2d(48, 1, 3, padding=1)
        self.pm.residual_block = nn.Sequential(*(LatentResidual() for _ in range(8)))

    def embed(self, pixels, chunks):
        image, audio = pack_frames(pixels), pack_audio(chunks)
        for block in self.irn.operations:
            image, audio = block(image, audio)
        return unpack_frames(image).clamp(0, 1)

    def recover(self, pixels):
        image = pack_frames(pixels)
        latent = self.pm.residual_block(self.pm.conv_in(image))
        for block in reversed(self.irn.operations):
            image, latent = block.inverse(image, latent)
        return unpack_audio(latent)


class AudioResidual(nn.Module):
    def __init__(self, channels, width, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, width, 1)
        self.bn1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(width, width, 3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm1d(width)
        self.identity_downsample = (
            nn.Sequential(
                nn.Conv1d(channels, width, 1, stride=stride, bias=False),
                nn.BatchNorm1d(width),
            )
            if stride > 1
            else nn.Identity()
        )

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.identity_downsample(x))


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(3, stride=2, padding=1)
        previous = 64
        for index, width in enumerate((64, 128, 256, 512), 1):
            stage = nn.Sequential(
                AudioResidual(previous, width, 1 if index == 1 else 2),
                AudioResidual(width, width, 1),
            )
            setattr(self, f"layer{index}", stage)
            previous = width
        self.fc = nn.Linear(512, 32)

    def forward(self, chunks):
        x = self.maxpool(F.relu(self.bn1(self.conv1(chunks))))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage(x)
        return F.normalize(self.fc(F.adaptive_avg_pool1d(x, 1).flatten(1)), dim=1)


ROOT = Path(
    os.environ.get(
        "T005_MODELS", Path(__file__).resolve().parents[2] / "models" / "t005"
    )
)
DEFAULT_WEIGHTS = ROOT / "weights" / "t005_facial.npz"


def verify_weights(path):
    expected = (
        (Path(__file__).resolve().parent / "weights.sha256")
        .read_text("ascii")
        .split()[0]
    )
    if not path.is_file():
        raise FileNotFoundError(f"缺少推理权重 {path}。请参见 README.md。")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("推理权重 SHA-256 不符。请使用本版本的 t005_facial.npz。")
    return digest


class Inference:
    def __init__(self, checkpoint=DEFAULT_WEIGHTS, device="auto"):
        self.digest = verify_weights(Path(checkpoint))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in {"cpu", "cuda"}:
            raise ValueError("T005_DEVICE 必须为 auto、cuda 或 cpu。")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("未检测到可用的 CUDA。可指定 T005_DEVICE=cpu。")
        self.device = torch.device(device)
        self.generator = Generator()
        self.encoder = AudioEncoder()
        with np.load(checkpoint, allow_pickle=False) as tensors:
            for prefix, network in (
                ("generator.", self.generator),
                ("encoder.", self.encoder),
            ):
                state = {
                    k[len(prefix) :]: torch.from_numpy(tensors[k])
                    for k in tensors.files
                    if k.startswith(prefix)
                }
                network.load_state_dict(state, strict=True)
                network.to(self.device).eval()

    @torch.inference_mode()
    def transform(self, frames, audio=None):
        results = []
        if audio is not None and len(audio) != len(frames) * 640:
            raise ValueError("语音与画面长度不一致。")
        for start in range(0, len(frames), 8):
            batch = torch.from_numpy(frames[start : start + 8]).to(self.device)
            pixels = batch.permute(0, 3, 1, 2).float() / 255
            if audio is None:
                out = self.generator.recover(pixels).flatten()
            else:
                samples = audio[start * 640 : (start + len(batch)) * 640]
                chunks = torch.from_numpy(samples).to(self.device).view(-1, 640)
                out = self.generator.embed(pixels, chunks)
                out = (out * 255).round().byte().permute(0, 2, 3, 1)
            results.append(out.cpu().numpy())
        return np.concatenate(results)

    @torch.inference_mode()
    def mismatch(self, recovered, observed):
        def features(wave):
            blocks = torch.from_numpy(wave).to(self.device).view(-1, 1, 160)
            return torch.cat([self.encoder(chunk) for chunk in blocks.split(100)])

        distance = 1 - F.cosine_similarity(features(recovered), features(observed))
        return distance.cpu().numpy()
