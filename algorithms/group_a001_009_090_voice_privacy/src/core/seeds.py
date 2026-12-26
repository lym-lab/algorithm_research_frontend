"""稳定随机源：禁止裸 np.random.* / random.*。"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


def stable_seed(*parts: str) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


def seed_everything(*parts: str) -> int:
    """按 (manifest_sha, idx, tag) 生成可复现种子并播种全部 RNG。"""
    seed = stable_seed(*parts)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed
