
from pathlib import Path

import numpy as np
import soundfile as sf

from lcbc import calculate_lcbc
from embed_zero_demo import embed_bit_zero
from embed_one_demo import embed_bit_one


# ---------- 配置 ----------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data" / "test.wav"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "watermarked_demo.wav"

WATERMARK = "01011010"

EMBEDDING_RATE = 10
GAMMA = 0.136

T0 = 0.99
T1 = 0.80


def main():
    # 1. 读取原始音频
    audio, sr = sf.read(INPUT_PATH, dtype="float64")

    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("需要双声道 WAV 音频")

    if sr != 44100:
        raise ValueError("本次演示要求 44100 Hz 采样率")

    L = sr // EMBEDDING_RATE

    if len(audio) < len(WATERMARK) * L:
        raise ValueError("音频过短，无法容纳完整水印")

    # 复制音频，保留原始数据
    result = audio.copy()

    print("========== 水印嵌入 ==========")
    print("原始水印：", WATERMARK)

    # 2. 每一帧嵌入一个比特
    for i, bit in enumerate(WATERMARK):

        start = i * L
        end = start + L

        frame = result[start:end]

        left = frame[:, 0].copy()
        right = frame[:, 1].copy()

        if bit == "0":
            new_left, new_right, _ = embed_bit_zero(
                left, right,
                gamma=GAMMA,
                T0=T0
            )
        else:
            new_left, new_right, _ = embed_bit_one(
                left, right,
                gamma=GAMMA,
                T1=T1
            )

        # 把修改后的采样写回音频
        result[start:end, 0] = new_left
        result[start:end, 1] = new_right

        rho = calculate_lcbc(
            new_left, new_right, GAMMA
        )

        print(
            f"帧 {i+1}: 嵌入 {bit}, "
            f"LCBC = {rho:.6f}"
        )

    # 3. 保存为真正的 WAV 文件
    peak = np.max(np.abs(result))

    if peak > 1:
        raise ValueError(
            "输出存在超出 [-1,1] 的采样值，"
            "需要先处理削波风险"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sf.write(
        OUTPUT_PATH,
        result,
        sr,
        subtype="PCM_16"
    )

    print("\n音频已保存：", OUTPUT_PATH)

    # 4. 重新读取保存后的 WAV
    received, received_sr = sf.read(
        OUTPUT_PATH, dtype="float64"
    )

    if received_sr != sr:
        raise ValueError("保存后的采样率发生变化")

    # 5. 盲提取：只使用收到的音频
    threshold = (T0 + T1) / 2

    extracted = ""

    print("\n========== 水印提取 ==========")

    for i in range(len(WATERMARK)):

        start = i * L
        end = start + L

        frame = received[start:end]

        rho = calculate_lcbc(
            frame[:, 0], frame[:, 1], GAMMA
        )

        bit = "0" if rho > threshold else "1"

        extracted += bit

        print(
            f"帧 {i+1}: LCBC={rho:.6f}, "
            f"提取={bit}"
        )

    # 6. 检查最终结果
    errors = sum(
        a != b for a, b in zip(WATERMARK, extracted)
    )

    ber = errors / len(WATERMARK)

    print("\n========== 最终结果 ==========")
    print("原始水印：", WATERMARK)
    print("提取水印：", extracted)
    print(f"BER：{ber:.2%}")
    print("是否完全恢复：", WATERMARK == extracted)


if __name__ == "__main__":
    main()
