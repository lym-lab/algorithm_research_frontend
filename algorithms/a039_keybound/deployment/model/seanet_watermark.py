"""Multiscale convolutional backbone for the KeyBound watermark prototype."""

from torch import nn


LATENT_CHANNELS = 128
STRIDES = (2, 4, 5, 4)
CHANNELS = (16, 32, 64, 96, LATENT_CHANNELS)


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        hidden = channels // 2
        self.layers = nn.Sequential(
            nn.ELU(),
            nn.Conv1d(channels, hidden, 3, padding=dilation, dilation=dilation),
            nn.ELU(),
            nn.Conv1d(hidden, channels, 1),
        )

    def forward(self, audio):
        return audio + self.layers(audio)


def build_encoder():
    layers = [nn.Conv1d(1, CHANNELS[0], 7, padding=3)]
    for inputs, outputs, stride in zip(CHANNELS[:-1], CHANNELS[1:], STRIDES):
        layers.extend(ResidualUnit(inputs, dilation) for dilation in (1, 3, 9))
        layers.extend([
            nn.ELU(),
            nn.Conv1d(inputs, outputs, 2 * stride + 1, stride=stride, padding=stride),
        ])
    layers.extend([nn.ELU(), nn.Conv1d(LATENT_CHANNELS, LATENT_CHANNELS, 7, padding=3)])
    return nn.Sequential(*layers)


def build_generator():
    layers = [nn.Conv1d(LATENT_CHANNELS, LATENT_CHANNELS, 7, padding=3)]
    for inputs, outputs, stride in zip(reversed(CHANNELS[1:]), reversed(CHANNELS[:-1]), reversed(STRIDES)):
        layers.extend([
            nn.ELU(),
            nn.ConvTranspose1d(inputs, outputs, 2 * stride + 1, stride=stride,
                               padding=stride, output_padding=stride - 1),
        ])
        layers.extend(ResidualUnit(outputs, dilation) for dilation in (1, 3, 9))
    layers.extend([nn.ELU(), nn.Conv1d(CHANNELS[0], 1, 7, padding=3)])
    return nn.Sequential(*layers)
