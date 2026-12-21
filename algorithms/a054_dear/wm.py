"""水印比特 <-> 载荷文本，以及同步搜索等工具。

论文使用固定长度的 {−1,+1} 比特串（训练 64/100 bit，评测 100 bit）。
本实现把任意文本载荷映射成 n_bits 个比特：
    payload(UTF-8 bytes) -> MSB-first bit stream -> 前缀写满 n_bits
    不足部分用 HMAC(key, payload) 派生的伪随机比特补齐（保证可复算/可校验）
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Optional, Tuple

import numpy as np


# 固定同步字：前 8 位固定，用于判定整体极性翻转（不需要重新训练，模型对比特取值无偏好）。
PILOT_BITS = 8
PILOT_PATTERN = np.array([1, -1, 1, 1, -1, -1, 1, -1], dtype=np.float32)


def _hmac_bits(key: str, msg: bytes, n: int) -> np.ndarray:
    out = np.zeros(0, dtype=np.int8)
    counter = 0
    while out.size < n:
        d = hmac.new(key.encode("utf-8"), msg + counter.to_bytes(4, "little"),
                     hashlib.sha256).digest()
        out = np.concatenate([out, np.unpackbits(np.frombuffer(d, dtype=np.uint8))])
        counter += 1
    return out[:n].astype(np.int8)


def payload_to_bits(payload: str, n_bits: int = 100, key: str = "A054-DeAR",
                    pilot: bool = True) -> np.ndarray:
    """返回 (n_bits,) 的 int8，取值 {0,1}。

    pilot=True 时把前 PILOT_BITS 位留给固定同步字（见 resolve_polarity），
    载荷实际占用 n_bits-PILOT_BITS 位（100 bit 协议下为 92 bit）。
    """
    body = n_bits - PILOT_BITS if (pilot and n_bits > PILOT_BITS + 8) else n_bits
    raw = payload.encode("utf-8")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.int8)
    if bits.size > body:
        bits = bits[:body]
    if bits.size < body:
        pad = _hmac_bits(key, raw, body - bits.size)
        bits = np.concatenate([bits, pad])
    if body != n_bits:
        pil = ((PILOT_PATTERN + 1) // 2).astype(np.int8)     # {-1,+1} -> {0,1}
        bits = np.concatenate([pil, bits])
    return bits


def resolve_polarity(soft: np.ndarray, min_evidence: int = 7) -> Tuple[np.ndarray, bool]:
    """用前 PILOT_BITS 位的已知同步字判定信道是否发生了整体极性翻转。

    soft: decoder 输出的软判决（± 实数），前 PILOT_BITS 位对应同步字。
    返回 (可能已翻转的 soft, 是否翻转)。

    只用"证据足够强"时翻转（符号一致数 ≥ min_evidence 且反向 ≤ PILOT_BITS-min_evidence），
    避免随机比特串被误判：对随机串，单侧达到 7/8 的概率约 3.5%，
    两侧同时满足的概率不足 0.2%。
    """
    s = np.asarray(soft, dtype=np.float32).reshape(-1)
    if s.size < PILOT_BITS:
        return s, False
    head = s[:PILOT_BITS]
    pos = int(np.sum(np.sign(head) == PILOT_PATTERN))
    neg = PILOT_BITS - pos
    if neg >= min_evidence and pos <= PILOT_BITS - min_evidence:
        return -s, True
    return s, False


def key_bits(n_bits: int = 100, key: str = "A054-DeAR") -> np.ndarray:
    """无载荷时，用 key 直接派生随机比特串（与论文"固定比特序列"等价）。"""
    return _hmac_bits(key, b"", n_bits)


def bits_to_pm1(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.float32) * 2 - 1)


def pm1_to_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x) > 0).astype(np.int8)


def bits_to_text(bits: np.ndarray) -> str:
    """尽力而为地把比特解码成 UTF-8 文本（低位截断到字节边界）。"""
    b = pm1_to_bits(bits) if np.asarray(bits).min() < 0 else np.asarray(bits, dtype=np.int8)
    b = b[: (len(b) // 8) * 8]
    if b.size == 0:
        return ""
    raw = np.packbits(b).tobytes()
    try:
        txt = raw.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        txt = raw.decode("latin-1", errors="replace")
    return "".join(c if 32 <= ord(c) < 127 or c in "，。！？、" else "·" for c in txt)


def ber(extracted_pm1: np.ndarray, expected_bits: np.ndarray) -> Tuple[float, float]:
    """返回 (ACC, BER)，单位 %。

    expected_bits 允许两种约定：{0,1} 或 {−1,+1}（自动识别）。
    """
    got = pm1_to_bits(extracted_pm1)
    exp = np.asarray(expected_bits)
    if exp.min() < 0:
        exp = pm1_to_bits(exp)
    exp = exp.astype(np.int8)
    n = min(len(got), len(exp))
    acc = float((got[:n] == exp[:n]).mean())
    return acc * 100.0, (1 - acc) * 100.0


def shift_signal(y: np.ndarray, shift: int) -> np.ndarray:
    """正 shift 表示采样点滞后（在头部补 shift 个点，尾部截断）。"""
    if shift == 0:
        return y
    out = np.zeros_like(y)
    if shift > 0:
        out[shift:] = y[: len(y) - shift]
    else:
        out[:shift] = y[-shift:]
    return out
