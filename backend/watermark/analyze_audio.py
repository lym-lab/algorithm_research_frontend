
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lcbc import calculate_lcbc


# ---------- 配置 ----------
BASE_DIR = Path(__file__).resolve().parents[1]

AUDIO_PATH = BASE_DIR / "data" / "test.wav"
OUTPUT_DIR = BASE_DIR / "output"

EMBEDDING_RATE = 10  # 每秒 10 bit
GAMMA = 0.136


def main():
    # 1. 读取双声道音频
    audio, sample_rate = sf.read(
        AUDIO_PATH,
        dtype="float64"
    )

    print("音频形状：", audio.shape)
    print("采样率：", sample_rate)

    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("请输入双声道 WAV 音频")

    # 2. 根据嵌入速率计算帧长
    L = round(sample_rate / EMBEDDING_RATE)

    if not np.isclose(
        L * EMBEDDING_RATE, sample_rate
    ):
        raise ValueError("采样率无法整除目标嵌入速率")

    N = len(audio) // L
    M = int(np.floor(GAMMA * L))

    if N == 0:
        raise ValueError("音频长度不足一帧")

    print("每帧采样点 L =", L)
    print("DCT 选取系数 M =", M)
    print("完整帧数 N =", N)

    # 3. 对每一帧计算 LCBC
    rhos = np.full(N, np.nan)

    for i in range(N):
        start = i * L
        end = (i + 1) * L

        frame = audio[start:end]

        left = frame[:, 0]
        right = frame[:, 1]

        try:
            rhos[i] = calculate_lcbc(
                left, right, GAMMA
            )
        except ValueError:
            # 静音等无法计算相关系数的帧
            pass

    valid = np.isfinite(rhos)

    if not np.any(valid):
        raise ValueError("所有帧均无法计算 LCBC")

    print("\nLCBC 统计结果：")
    print("有效帧数：", np.sum(valid))
    print("无效帧数：", np.sum(~valid))
    print("平均值：", round(np.mean(rhos[valid]), 4))
    print("最小值：", round(np.min(rhos[valid]), 4))
    print("最大值：", round(np.max(rhos[valid]), 4))

    print("\n前 10 帧：")
    for i in range(min(10, N)):
        print(f"第 {i+1} 帧：rho = {rhos[i]:.4f}")

    # 4. 绘制 LCBC 随时间变化的曲线
    times = np.arange(N) * L / sample_rate

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 4))
    plt.plot(times, rhos, linewidth=1.2)

    plt.xlabel("Time (s)")
    plt.ylabel("LCBC (Pearson correlation)")
    plt.title("LCBC of Stereo Audio")
    plt.ylim(-1.05, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = OUTPUT_DIR / "lcbc_curve.png"
    plt.savefig(save_path, dpi=160)
    plt.close()

    print("\n图像已保存：", save_path)


if __name__ == "__main__":
    main()
