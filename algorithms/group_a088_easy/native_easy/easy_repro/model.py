from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


RATE = 16_000
STRIDES = (2, 4, 5, 8)
HOP = 320


@dataclass(frozen=True)
class Architecture:
    channels: int = 256
    width: int = 32
    quantizers: int = 8
    codebook_size: int = 1024
    speaker_blocks: int = 3
    attention_layers: int = 2
    attention_heads: int = 4
    emotion_scope: str = "remaining"


def valid_frames(lengths, frames):
    return torch.arange(frames, device=lengths.device) < (lengths[:, None] + HOP - 1) // HOP


def masked_mean(features, mask):
    return (features * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class LogMel(nn.Module):
    def __init__(self, fft_size=1024, bands=80):
        super().__init__()
        hz = torch.linspace(0, RATE / 2, fft_size // 2 + 1)
        max_mel = 2595 * torch.log10(torch.tensor(1 + RATE / 1400))
        edges = 700 * (10 ** (torch.linspace(0, max_mel, bands + 2) / 2595) - 1)
        up = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
        down = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
        self.fft_size = fft_size
        self.register_buffer("window", torch.hann_window(fft_size), persistent=False)
        self.register_buffer("filters", torch.minimum(up, down).clamp_min(0), persistent=False)

    def forward(self, waveform):
        spectrum = torch.stft(waveform.float(), self.fft_size, HOP, window=self.window,
                              pad_mode="constant", return_complex=True)
        spectrum = spectrum.abs()[..., :waveform.shape[-1] // HOP]
        return (self.filters @ spectrum).clamp_min(1e-5).log()


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(channels, 2 * channels, 3, padding=dilation, dilation=dilation)
        self.out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        return x + self.out(F.glu(self.conv(x), dim=1))


class SpeakerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.channels
        self.spectral = nn.Sequential(nn.Linear(80, width), nn.GELU(), nn.Linear(width, width))
        self.temporal = nn.ModuleList(ResidualBlock(width, 2 ** i) for i in range(config.speaker_blocks))
        self.attention = nn.ModuleList(
            nn.TransformerEncoderLayer(width, config.attention_heads, 2 * width,
                                       dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(config.attention_layers)
        )

    def forward(self, mel, mask):
        x = self.spectral(mel.transpose(1, 2)).transpose(1, 2)
        for layer in self.temporal:
            x = layer(x * mask[:, None])
        x = x.transpose(1, 2)
        for layer in self.attention:
            x = layer(x, src_key_padding_mask=~mask)
        return masked_mean(x, mask)


def stride_filter(stride):
    kernel = 2 * stride + stride % 2
    return kernel, (kernel - stride) // 2


class WaveEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        widths = [config.width, config.width * 2, config.width * 4, config.channels]
        previous = widths[0]
        layers = [nn.Conv1d(1, previous, 7, padding=3)]
        for size, stride in zip(widths, STRIDES):
            kernel, padding = stride_filter(stride)
            layers.extend([ResidualBlock(previous), nn.LeakyReLU(0.1),
                           nn.Conv1d(previous, size, kernel, stride, padding)])
            previous = size
        self.layers = nn.Sequential(*layers)

    def forward(self, waveform):
        return self.layers(waveform[:, None]).transpose(1, 2)


class WaveDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.channels
        layers = [nn.Conv1d(width * 2, width, 7, padding=3)]
        for size, stride in zip((config.width * 4, config.width * 2, config.width, config.width), reversed(STRIDES)):
            kernel, padding = stride_filter(stride)
            layers.extend([nn.LeakyReLU(0.1), nn.ConvTranspose1d(width, size, kernel, stride, padding),
                           ResidualBlock(size), ResidualBlock(size, 3)])
            width = size
        layers.extend([nn.LeakyReLU(0.1), nn.Conv1d(width, 1, 7, padding=3), nn.Tanh()])
        self.layers = nn.Sequential(*layers)

    def forward(self, codes, speaker):
        speaker = speaker[:, None].expand_as(codes)
        return self.layers(torch.cat((codes, speaker), dim=-1).transpose(1, 2))[:, 0]


class ResidualQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.codebooks = nn.ModuleList(
            nn.Embedding(config.codebook_size, config.channels) for _ in range(config.quantizers)
        )
        for book in self.codebooks:
            nn.init.normal_(book.weight, std=0.05)

    def forward(self, x, mask):
        residual = x
        quantized, straight, losses = [], [], []
        for book in self.codebooks:
            with torch.no_grad():
                values, weights = residual.float(), book.weight.float()
                indices = (weights.square().sum(-1) - 2 * values @ weights.T).argmin(-1)
            q = book(indices)
            if self.training:
                commitment = (residual - q.detach()).square().mean(-1)
                codebook = (q - residual.detach()).square().mean(-1)
                losses.append((commitment + codebook)[mask].mean())
            straight.append(residual + (q - residual).detach())
            quantized.append(q)
            residual = residual - q.detach()
        summed = torch.stack(quantized).sum(0)
        return quantized, straight, x + (summed - x).detach(), sum(losses)

    @torch.no_grad()
    def search(self, x, mask, width):
        original, straight, _, commitment = self(x, mask)
        channels = x.shape[-1]
        flat = x.reshape(-1, channels).float()
        greedy = [layer.reshape(-1, channels) for layer in original]
        weights = [book.weight.float() for book in self.codebooks[1:]]
        norms = [book.square().sum(-1) for book in weights]
        searched = [[] for _ in weights]
        block_size = max(1, min(256, (1 << 20) // (width * self.codebooks[0].num_embeddings)))

        for start in range(0, len(flat), block_size):
            end = min(start + block_size, len(flat))
            values = flat[start:end]
            first = greedy[0][start:end]
            # Keep the linguistic code and search only in the residual codebooks.
            residual = (values - first)[:, None]
            history = torch.empty((len(values), 1, 0), dtype=torch.long, device=x.device)
            rows = torch.arange(len(values), device=x.device)[:, None]
            for book, norm in zip(weights, norms):
                distances = residual.square().sum(-1, keepdim=True) + norm - 2 * residual @ book.T
                nearest = distances.flatten(1).topk(width, dim=-1, largest=False).indices
                previous, indices = nearest.div(len(book), rounding_mode="floor"), nearest % len(book)
                residual = residual[rows, previous] - book[indices]
                history = torch.cat((history[rows, previous], indices[..., None]), dim=-1)

            candidate = [book[history[:, 0, index]].to(x.dtype) for index, book in enumerate(weights)]
            candidate_sum = torch.stack([first, *candidate]).sum(0)
            greedy_sum = torch.stack([layer[start:end] for layer in greedy]).sum(0)
            improved = (values - candidate_sum).square().sum(-1) < (values - greedy_sum).square().sum(-1)
            for output, value, fallback in zip(searched, candidate, greedy[1:]):
                output.append(torch.where(improved[:, None], value, fallback[start:end]))

        selected = [original[0], *(torch.cat(parts).reshape_as(x) for parts in searched)]
        return selected, straight, torch.stack(selected).sum(0), commitment


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


class Easy(nn.Module):
    def __init__(self, config, speakers, tokens, emotion_dim):
        super().__init__()
        if config.quantizers < 2 or config.emotion_scope not in {"last", "remaining"}:
            raise ValueError("EASY needs at least two quantizers and a valid emotion_scope")
        self.config = config
        self.mel = LogMel()
        self.speaker = SpeakerEncoder(config)
        self.encoder = WaveEncoder(config)
        self.quantizer = ResidualQuantizer(config)
        self.decoder = WaveDecoder(config)
        self.speaker_head = nn.Linear(config.channels, speakers)
        self.semantic_head = nn.Linear(config.channels, tokens)
        self.emotion_head = nn.Linear(config.channels, emotion_dim)
        self.speaker_grl = nn.Linear(config.channels, speakers)
        self.semantic_grl = nn.Linear(config.channels, tokens)

    def encode(self, audio, lengths, *, rvq_beam_width=1):
        mask = valid_frames(lengths, audio.shape[-1] // HOP)
        speaker = self.speaker(self.mel(audio), mask)
        residual = self.encoder(audio) - speaker[:, None]
        if rvq_beam_width > 1:
            layers, straight, codes, commitment = self.quantizer.search(residual, mask, rvq_beam_width)
        else:
            layers, straight, codes, commitment = self.quantizer(residual, mask)
        return speaker, layers, straight, codes, commitment, mask

    def forward(self, audio, lengths, speaker_ids, tokens, emotion, grl_scale):
        speaker, _, straight, codes, commitment, mask = self.encode(audio, lengths)
        output = self.decoder(codes * mask[..., None], speaker)
        delta = (self.mel(audio) - self.mel(output)).transpose(1, 2)[mask]
        reconstruction = delta.abs().mean() + delta.square().mean().clamp_min(1e-12).sqrt()
        losses = self.distillation_losses(speaker, straight, mask, speaker_ids, tokens, emotion, grl_scale)
        return output, {"rec": reconstruction, "com": commitment, **losses}

    def distillation_losses(self, speaker, straight, mask, speaker_ids, tokens, emotion, grl_scale):
        speaker_loss = F.cross_entropy(self.speaker_head(speaker), speaker_ids)
        semantic_loss = F.cross_entropy(self.semantic_head(straight[0][mask]), tokens[mask])
        emotion_losses = []
        selected = straight[-1:] if self.config.emotion_scope == "last" else straight[1:]
        target = emotion[mask].float().softmax(dim=-1)
        for layer in selected:
            kl = F.kl_div(self.emotion_head(layer[mask]).float().log_softmax(-1), target, reduction="batchmean")
            reversed_layer = ReverseGradient.apply(layer, grl_scale)
            semantic_adv = F.cross_entropy(self.semantic_grl(reversed_layer[mask]), tokens[mask])
            speaker_adv = F.cross_entropy(self.speaker_grl(masked_mean(reversed_layer, mask)), speaker_ids)
            emotion_losses.append(kl + semantic_adv + speaker_adv)
        return {"spk": speaker_loss, "lin": semantic_loss, "emo": torch.stack(emotion_losses).mean()}
