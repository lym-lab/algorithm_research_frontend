
import numpy as np
import soundfile as sf
from pathlib import Path
from paper_dct import paper_dct, paper_idct

from lcbc import calculate_lcbc


def embed_bit_zero(left, right, gamma=0.136,
                   T0=0.99, delta_alpha=0.1):
    """
    论文 Algorithm 1：嵌入比特 0。
    目标：修改后的 LCBC >= T0。
    """
    L = len(left)
    M = int(np.floor(gamma * L))

    # 1. DCT 变换
    X_left = paper_dct(left)
    X_right = paper_dct(right)

    # 2. 选取参与嵌入的系数
    A = X_left[:M].copy()
    B = X_right[:M].copy()

    # 3. 计算共同序列 D
    D = (A + B) / 2

    # 4. 从 alpha=0 开始逐步增大
    for step in range(int(np.ceil(1 / delta_alpha)) + 1):
        alpha = min(step * delta_alpha, 1.0)

        # 始终从原始系数 A、B 计算
        A_new = A + alpha * (D - A)
        B_new = B + alpha * (D - B)

        rho = np.corrcoef(A_new, B_new)[0, 1]

        print(f"alpha={alpha:.1f}, LCBC={rho:.6f}")

        if rho >= T0:
            # 5. 用修改后的系数替换前 M 项
            X_left[:M] = A_new
            X_right[:M] = B_new

            # 6. IDCT 恢复时域音频
            left_new = paper_idct(X_left)
            right_new = paper_idct(X_right)

            return left_new, right_new, alpha

    raise RuntimeError("未能达到目标 LCBC 阈值")


# ---------- 使用真实音频验证 ----------
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    audio, sr = sf.read(BASE_DIR / "data" / "test.wav")

    L = round(sr / 10)

    left = audio[:L, 0].copy()
    right = audio[:L, 1].copy()

    # 测试数据原本左右声道完全相同。
    # 临时给右声道增加一点差异，以观察嵌入效果。
    t = np.arange(L) / sr
    right += 0.02 * np.sin(2 * np.pi * 660 * t)

    print("嵌入前 LCBC：",
        calculate_lcbc(left, right))

    left_new, right_new, alpha = embed_bit_zero(
        left, right
    )

    rho_after = calculate_lcbc(left_new, right_new)

    print("\n========== 实验结果 ==========")
    print("最终 alpha =", round(alpha, 4))
    print("嵌入后 LCBC =", round(rho_after, 6))
    print("是否满足 rho >= 0.99：", rho_after >= 0.99)
