
import numpy as np
from paper_dct import paper_dct


def calculate_lcbc(left, right, gamma=0.136):
    """
    计算一帧立体声音频的 LCBC。
    对应论文第 3.1 节，公式 (3)～(7)。
    """

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)

    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("左右声道必须是一维数组")

    if len(left) != len(right):
        raise ValueError("左右声道长度必须相同")

    if not 0 < gamma <= 1:
        raise ValueError("gamma 必须在 (0, 1] 内")

    # 1. 对左右声道分别进行 DCT
    X_left = paper_dct(left)
    X_right = paper_dct(right)

    # 2. 根据论文公式 (5) 确定 M
    L = len(left)
    M = int(np.floor(gamma * L))

    if M < 2:
        raise ValueError("选取的 DCT 系数数量不足")

    # 3. 只选择前 M 个系数
    selected_left = X_left[:M]
    selected_right = X_right[:M]

    # 防止静音等特殊情况导致除零
    if (np.std(selected_left) < 1e-12 or
            np.std(selected_right) < 1e-12):
        raise ValueError("该帧 DCT 系数方差过小")

    # 4. 计算 Pearson 相关系数
    rho = np.corrcoef(
        selected_left,
        selected_right
    )[0, 1]

    return float(rho)


# ---------- 以下为测试代码 ----------

sample_rate = 44100
L = 4410  # 10 bps，每帧 0.1 秒

t = np.arange(L) / sample_rate

# 模拟左声道：两个不同频率的正弦波
left = (
    0.6 * np.sin(2 * np.pi * 440 * t)
    + 0.25 * np.sin(2 * np.pi * 880 * t)
)

# 情况 1：左右声道完全相同
rho1 = calculate_lcbc(left, left)

# 情况 2：右声道与左声道相似，但有差异
rng = np.random.default_rng(42)
right = 0.9 * left + 0.1 * rng.standard_normal(L)

rho2 = calculate_lcbc(left, right)

# 情况 3：右声道改为独立随机噪声
noise = rng.standard_normal(L)
rho3 = calculate_lcbc(left, noise)

print("每帧采样点数 L =", L)
print("选取的 DCT 系数 M =", int(0.136 * L))

print("\nLCBC 测试结果：")
print("左右声道完全相同：", round(rho1, 4))
print("左右声道比较相似：", round(rho2, 4))
print("右声道为随机噪声：", round(rho3, 4))
