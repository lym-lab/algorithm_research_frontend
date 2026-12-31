"""Learnable orthogonal Householder anonymizer and paired angular loss."""
import torch
from torch import nn
from torch.nn import functional as F


def reflect(x, directions):
    """Apply H_1 first and H_q last to each column vector."""
    lengths = directions.norm(dim=-1, keepdim=True)
    unit = directions / torch.where(lengths == 0, 1.0, lengths)
    for v in unit.unbind(dim=1):
        x = x - 2 * (x * v).sum(dim=-1, keepdim=True) * v
    return x


class LOH(nn.Module):
    def __init__(self, dim=192, layers=12, reflections=50):
        super().__init__()
        self.reflections = reflections
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.convs = nn.ModuleList(
            nn.Conv1d(1, dim, kernel_size=3, padding=1, dtype=torch.float32)
            for _ in range(layers)
        )

    def directions(self, centered):
        # [B, 1, D] -> [B, D, D] -> [B, D, q] -> [B, q, D].
        # Each network is conditioned on the centered original embedding.
        signal = centered.unsqueeze(1)
        for conv in self.convs:
            yield F.adaptive_avg_pool1d(conv(signal), self.reflections).transpose(1, 2)

    def forward(self, original):
        centered = original - self.mean
        result = centered
        # Eq. (9) writes W_1 ... W_L. For column vectors W_L acts first.
        for directions in reversed(list(self.directions(centered))):
            result = reflect(result, directions)
        return result + self.mean


class WeightedAAM(nn.Module):
    def __init__(self, speakers, dim=192):
        super().__init__()
        self.speakers = speakers
        self.weight = nn.Parameter(torch.empty(2 * speakers, dim, dtype=torch.float32))
        nn.init.xavier_uniform_(self.weight)

    def logits(self, samples, labels):
        similarity = F.linear(F.normalize(samples), F.normalize(self.weight))
        target = labels[:, None]
        paired = ((labels + self.speakers) % (2 * self.speakers))[:, None]
        target_cos = similarity.gather(1, target).clamp(-1 + 1e-7, 1 - 1e-7)
        paired_cos = similarity.gather(1, paired).clamp(-1 + 1e-7, 1 - 1e-7)
        target_logit = (target_cos.acos() + 0.2).cos()
        paired_logit = (paired_cos.acos() - 0.2).cos()
        return 30 * similarity.scatter(1, target, target_logit).scatter(1, paired, paired_logit)

    def forward(self, original, anonymous, labels):
        targets = torch.cat((labels, labels + self.speakers))
        samples = torch.cat((original, anonymous))
        return F.cross_entropy(self.logits(samples, targets), targets)


def cosine_loss(original, anonymous, weight=20):
    return weight * F.cosine_similarity(original, anonymous).clamp_min(0).mean()
