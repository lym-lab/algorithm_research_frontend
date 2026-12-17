from __future__ import annotations

import numpy as np
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes

FRAME_LEN = 576


def gen_key() -> bytes:
    return get_random_bytes(16)


def _ctr(key: bytes, obj_index: int, data: bytes, decrypt: bool = False) -> bytes:
    nonce = obj_index.to_bytes(8, "big")
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce, initial_value=b"\0" * 8)
    return cipher.decrypt(data) if decrypt else cipher.encrypt(data)


def _apply(pcm: np.ndarray, spans, keys, decrypt: bool,
           frame_len: int = FRAME_LEN) -> np.ndarray:
    out = np.array(pcm, dtype=np.int16, copy=True)
    flat = out.view(np.uint8)
    for j, (fs, fe) in enumerate(spans):
        b0 = fs * frame_len * 2
        b1 = min((fe + 1) * frame_len * 2, flat.size)
        chunk = bytes(flat[b0:b1])
        res = _ctr(keys[j % len(keys)], j, chunk, decrypt=decrypt)
        flat[b0:b1] = np.frombuffer(res, dtype=np.uint8)
    return out


def encrypt_spans(pcm: np.ndarray, spans: list[tuple[int, int]], keys: list[bytes],
                  frame_len: int = FRAME_LEN) -> np.ndarray:
    return _apply(pcm, spans, keys, decrypt=False, frame_len=frame_len)


def decrypt_spans(pcm: np.ndarray, spans: list[tuple[int, int]], keys: list[bytes],
                  frame_len: int = FRAME_LEN) -> np.ndarray:
    return _apply(pcm, spans, keys, decrypt=True, frame_len=frame_len)
