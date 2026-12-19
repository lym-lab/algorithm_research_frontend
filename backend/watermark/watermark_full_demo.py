"""A4/A5 demo: repeat-encrypted watermark embedding and blind extraction.
Place this file in backend/watermark/ and run from the repository root.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import soundfile as sf

from embed_zero_demo import embed_bit_zero
from embed_one_demo import embed_bit_one
from lcbc import calculate_lcbc
from watermark_codec import (
    bits_to_string,
    encrypt_watermark,
    decrypt_watermark,
    repeat_watermark,
)

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "test.wav"
OUTPUT_PATH = BASE_DIR / "output" / "watermarked_full.wav"

SYNC = "10110010"
PAYLOAD = "01011010"
KEY = 2026
RATE = 10
GAMMA = 0.136
T0 = 0.99
T1 = 0.80


def main():
    # 1. Read stereo audio and build the encrypted, repeated bitstream.
    audio, sr = sf.read(INPUT_PATH, dtype="float64")
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("请输入双声道 WAV 音频")
    if sr % RATE != 0:
        raise ValueError("采样率无法整除嵌入速率，请先转换采样率")

    L = sr // RATE
    N = len(audio) // L
    W = encrypt_watermark(SYNC, PAYLOAD, KEY)
    bitstream, K, remaining = repeat_watermark(W, N)
    block_size = len(W)

    print("========== 嵌入参数 ==========")
    print(f"采样率：{sr} Hz；每帧采样点：{L}；完整帧：{N}")
    print(f"单组加密水印 W：{bits_to_string(W)}")
    print(f"重复组数：{K}；实际嵌入：{len(bitstream)} bit；未使用帧：{remaining}")

    # 2. Embed each bit using the previously verified Algorithm 1 or 2.
    marked = audio.copy()
    for i, bit in enumerate(bitstream):
        start, end = i * L, (i + 1) * L
        left = marked[start:end, 0].copy()
        right = marked[start:end, 1].copy()

        # Earlier demo functions print every internal alpha/swap step.
        # Hide those debug messages and display progress per watermark block.
        try:
            with redirect_stdout(StringIO()):
                if bit == 0:
                    left_new, right_new, _ = embed_bit_zero(
                        left, right, gamma=GAMMA, T0=T0
                    )
                else:
                    left_new, right_new, _ = embed_bit_one(
                        left, right, gamma=GAMMA, T1=T1
                    )
        except Exception as exc:
            raise RuntimeError(f"第 {i + 1} 帧嵌入比特 {bit} 失败") from exc

        rho = calculate_lcbc(left_new, right_new, GAMMA)
        if (bit == 0 and rho < T0 - 1e-9) or (bit == 1 and rho > T1 + 1e-9):
            raise RuntimeError(f"第 {i + 1} 帧未满足嵌入阈值，LCBC={rho:.6f}")

        marked[start:end, 0] = left_new
        marked[start:end, 1] = right_new
        if (i + 1) % block_size == 0:
            print(f"已嵌入第 {(i + 1) // block_size}/{K} 组")

    # 3. Protect against silent PCM clipping.
    peak = float(np.max(np.abs(marked)))
    if peak > 1.0:
        raise ValueError(f"输出峰值 {peak:.4f} 超过 1，直接保存会削波")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUTPUT_PATH, marked, sr, subtype="PCM_16")
    print(f"\n已保存带水印音频：{OUTPUT_PATH}")

    # 4. Read the file again. Do not use the original audio for extraction.
    received, received_sr = sf.read(OUTPUT_PATH, dtype="float64")
    if received_sr != sr:
        raise RuntimeError("输出音频采样率改变")
    decision = (T0 + T1) / 2
    extracted = np.empty(len(bitstream), dtype=np.uint8)
    for i in range(len(bitstream)):
        start, end = i * L, (i + 1) * L
        frame = received[start:end]
        rho = calculate_lcbc(frame[:, 0], frame[:, 1], GAMMA)
        extracted[i] = 0 if rho > decision else 1

    # 5. Compare encrypted bits; independently decode/check each block.
    total_errors = int(np.count_nonzero(extracted != bitstream))
    print("\n========== 水印逐组提取 ==========")
    valid_count = 0
    payload_match_count = 0
    for k in range(K):
        start, end = k * block_size, (k + 1) * block_size
        recovered_W = extracted[start:end]
        sync_ok, payload = decrypt_watermark(
            recovered_W, sync_length=len(SYNC), key=KEY
        )
        block_errors = int(np.count_nonzero(recovered_W != W))
        valid_count += int(sync_ok)
        payload_match_count += int(sync_ok and payload == PAYLOAD)
        print(
            f"第 {k + 1} 组：同步校验={sync_ok}，"
            f"提取信息={payload if sync_ok else '不采用'}，"
            f"加密位错误={block_errors}"
        )

    print("\n========== 汇总 ==========")
    print(f"原始版权信息：{PAYLOAD}")
    print(f"嵌入总位数：{len(bitstream)}")
    print(f"加密比特错误数：{total_errors}")
    print(f"BER：{total_errors / len(bitstream):.2%}")
    print(f"通过同步校验：{valid_count}/{K} 组")
    print(f"版权信息完全正确：{payload_match_count}/{K} 组")
    print("提示：当前提取假设帧起点和帧长已知，尚未实现攻击后的重新同步。")


if __name__ == "__main__":
    main()
