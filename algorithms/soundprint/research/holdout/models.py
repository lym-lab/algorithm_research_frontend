import torch
from torch import nn
from torchvision.models.resnet import BasicBlock
import torchaudio


PRESETS = {
    "compact": ((8, 16, 32, 64, 96), 1),
    "nine-level": ((32, 64, 128, 256, 384, 512, 512, 512, 512), 4),
}


class ConvNeXtBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))
        self.scale = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, x):
        features = self.depthwise(x).permute(0, 2, 3, 1)
        return x + (self.mlp(features) * self.scale).permute(0, 3, 1, 2)


class Restoration(nn.Module):
    def __init__(self, preset, *, basic_cnn=False):
        super().__init__()
        widths, blocks = PRESETS[preset]

        def stage(width):
            if basic_cnn:
                return nn.Sequential(*(nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU())
                                       for _ in range(blocks)))
            return nn.Sequential(*(ConvNeXtBlock(width) for _ in range(blocks)))

        self.stem = nn.Conv2d(1, widths[0], 1)
        self.encoder = nn.ModuleList(stage(width) for width in widths)
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2)
                                  for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2)
                                for a, b in zip(widths, widths[1:]))
        self.merge = nn.ModuleList(nn.Conv2d(2 * w, w, 1) for w in widths[:-1])
        self.decoder = nn.ModuleList(stage(width) for width in widths[:-1])
        self.head = nn.Conv2d(widths[0], 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, magnitude):
        features = self.stem(magnitude)
        skips = []
        for encode, down in zip(self.encoder, self.down):
            features = encode(features)
            skips.append(features)
            features = down(features)
        features = self.encoder[-1](features)
        for i in reversed(range(len(skips))):
            features = self.merge[i](torch.cat((self.up[i](features), skips[i]), dim=1))
            features = self.decoder[i](features)
        return magnitude + self.head(features)


class Router(nn.Module):
    def __init__(self, sample_rate, classes):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate, n_fft=1024,
                                                       hop_length=256, n_mels=80)
        layers = [nn.Conv2d(1, 32, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(32),
                  nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1)]
        previous = 32
        for width, stride in zip((32, 64, 128, 256), (1, 2, 2, 2)):
            projection = None
            if stride != 1:
                projection = nn.Sequential(nn.Conv2d(previous, width, 1, stride, bias=False),
                                           nn.BatchNorm2d(width))
            layers += [BasicBlock(previous, width, stride, projection), BasicBlock(width, width)]
            previous = width
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(previous, classes)]
        self.network = nn.Sequential(*layers)

    def forward(self, waveform):
        return self.network(self.mel(waveform).clamp_min(1e-8).log())
