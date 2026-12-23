from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor


class KeyPool:
    '''The stored bits, not just the RNG seed, identify a trained model.'''

    def __init__(self, seed: int = 73, keys: Tensor | None = None) -> None:
        if keys is None:
            keys = torch.randint(2, (64, 512), generator=torch.Generator().manual_seed(seed))
        if keys.shape != (64, 512) or not ((keys == 0) | (keys == 1)).all():
            raise ValueError('Expected 64 binary keys of length 512')
        if keys.unique(dim=0).size(0) != 64:
            raise ValueError('Keys must be distinct')
        self.keys = keys.detach().float().clone()

    def lookup(self, index: int | Tensor) -> Tensor:
        indices = torch.as_tensor(index, device=self.keys.device)
        if indices.dtype not in (torch.int32, torch.int64) or ((indices < 0) | (indices >= 64)).any():
            raise ValueError('Expected integer key IDs in [0, 63]')
        return self.keys[indices].clone()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        bits = self.keys.cpu().byte()
        if path.suffix == '.json':
            path.write_text(json.dumps(bits.tolist()), encoding='utf-8')
        elif path.suffix == '.pt':
            torch.save(bits, path, pickle_protocol=2)
        else:
            raise ValueError('Use .json or .pt')

    @classmethod
    def load(cls, path: str | Path) -> 'KeyPool':
        path = Path(path)
        if path.suffix == '.json':
            return cls(keys=torch.tensor(json.loads(path.read_text(encoding='utf-8'))))
        if path.suffix == '.pt':
            return cls(keys=torch.load(path, map_location='cpu', weights_only=True))
        raise ValueError('Use .json or .pt')


def matching_score(logits: Tensor, key: Tensor, max_windows: bool = True) -> Tensor:
    '''Logits [batch, bits, windows] or [batch, bits]; zero predicts one.'''
    if logits.ndim == 2:
        logits = logits.unsqueeze(-1)
    if logits.ndim != 3 or logits.size(1) != 512 or key.shape not in ((512,), (logits.size(0), 512)):
        raise ValueError('Incompatible key and logits dimensions')
    scores = ((logits >= 0) == key.to(logits.device).unsqueeze(-1)).float().mean(1)
    return scores.amax(-1) if max_windows else scores
