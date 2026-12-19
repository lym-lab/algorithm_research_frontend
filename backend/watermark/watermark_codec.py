
from pathlib import Path

from numbers import Integral

import numpy as np
import soundfile as sf


def string_to_bits(text):
    """把二进制字符串转换为 NumPy 数组。"""
    if not isinstance(text, str) or not text:
        raise ValueError("比特字符串不能为空")

    if any(c not in "01" for c in text):
        raise ValueError("比特字符串只能包含 0 和 1")

    return np.array([int(c) for c in text], dtype=np.uint8)


def bits_to_string(bits):
    """把比特数组转换回字符串。"""
    return "".join(str(int(b)) for b in bits)


def generate_pn(length, key):
    """
    使用固定随机种子生成可重复的 PN 序列。
    """
    if isinstance(length, bool) or not isinstance(length, Integral) or length < 0:
        raise ValueError("PN length must be a non-negative integer; bool is not allowed")
    if isinstance(key, bool) or not isinstance(key, Integral) or key < 0:
        raise ValueError("PN seed must be a non-negative integer; bool is not allowed")
    rng = np.random.Generator(np.random.PCG64(key))
    return rng.integers(
        0, 2, size=length, dtype=np.uint8
    )


def encrypt_watermark(sync_bits, payload_bits, key):
    """
    对应论文公式 (11)、(12)。

    Q = [Q1, Q2, Q3]
    W = Q XOR P
    """
    sync = string_to_bits(sync_bits)
    payload = string_to_bits(payload_bits)

    # Q1 与 Q2 完全相同
    Q = np.concatenate([sync, sync, payload])

    P = generate_pn(len(Q), key)

    W = np.bitwise_xor(Q, P)

    return W


def decrypt_watermark(W, sync_length, key):
    """
    使用同一 PN 序列解密，并验证两份同步码。
    """
    W = np.asarray(W, dtype=np.uint8)

    if sync_length <= 0 or len(W) <= 2 * sync_length:
        raise ValueError("水印块或同步码长度不合法")

    if np.any((W != 0) & (W != 1)):
        raise ValueError("水印块只能包含 0 和 1")

    P = generate_pn(len(W), key)

    Q = np.bitwise_xor(W, P)

    Q1 = Q[:sync_length]
    Q2 = Q[sync_length:2 * sync_length]
    Q3 = Q[2 * sync_length:]

    synchronized = np.array_equal(Q1, Q2)

    return synchronized, bits_to_string(Q3)


def repeat_watermark(W, available_frames):
    """
    每帧嵌入一个比特。
    只使用能容纳完整水印块的帧。
    """
    block_length = len(W)

    K = available_frames // block_length

    if K < 1:
        raise ValueError("音频长度不足以容纳一组完整水印")

    repeated = np.tile(W, K)

    remaining = available_frames - len(repeated)

    return repeated, K, remaining


def main():
    # ---------- 实验参数 ----------
    SYNC = "10110010"
    PAYLOAD = "01011010"
    KEY = 2026

    RATE = 10

    BASE_DIR = Path(__file__).resolve().parents[1]
    audio_path = BASE_DIR / "data" / "test.wav"

    # 1. 构造并加密水印
    W = encrypt_watermark(SYNC, PAYLOAD, KEY)

    print("========== 水印构造 ==========")
    print("同步码 Q1：", SYNC)
    print("同步码 Q2：", SYNC)
    print("版权信息 Q3：", PAYLOAD)
    print("加密水印 W：", bits_to_string(W))
    print("单组水印长度：", len(W))

    # 2. 获取音频可用帧数
    audio, sr = sf.read(audio_path)

    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("输入必须为双声道音频")

    if sr % RATE != 0:
        raise ValueError("采样率不能整除嵌入速率")

    L = sr // RATE
    N = len(audio) // L

    repeated, K, remaining = repeat_watermark(W, N)

    print("\n========== 重复嵌入规划 ==========")
    print("音频总帧数 N：", N)
    print("完整重复次数 K：", K)
    print("计划嵌入比特数：", len(repeated))
    print("剩余未使用帧数：", remaining)

    # 3. 验证编码和解码逻辑
    print("\n========== 水印解密测试 ==========")

    block_length = len(W)

    for i in range(K):
        start = i * block_length
        end = start + block_length

        block = repeated[start:end]

        valid, payload = decrypt_watermark(
            block,
            sync_length=len(SYNC),
            key=KEY
        )

        print(
            f"第 {i + 1} 组："
            f"同步校验={valid}, "
            f"版权信息={payload}"
        )

    print("\n原始版权信息：", PAYLOAD)


if __name__ == "__main__":
    main()
