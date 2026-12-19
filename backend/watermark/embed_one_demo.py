
import numpy as np
import soundfile as sf
from pathlib import Path
from paper_dct import paper_dct, paper_idct

from lcbc import calculate_lcbc


def embed_bit_one(left, right, gamma=0.136, T1=0.8):
    """
    论文 Algorithm 2：嵌入比特 1。
    目标：修改后的 LCBC <= T1。
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)

    if left.ndim != 1 or right.ndim != 1 or len(left) != len(right):
        raise ValueError("左右声道必须是一维等长数组")

    if not 0 < gamma <= 1 or not -1 < T1 < 1:
        raise ValueError("参数 gamma 或 T1 不合法")

    # 1. DCT 变换
    L = len(left)
    M = int(np.floor(gamma * L))
    if M < 2:
        raise ValueError("可用的 DCT 系数不足")

    X_left = paper_dct(left)
    X_right = paper_dct(right)

    A = X_left[:M].copy()
    B = X_right[:M].copy()

    rho = float(np.corrcoef(A, B)[0, 1])
    if not np.isfinite(rho):
        raise ValueError("当前帧的 LCBC 无法计算")

    if rho <= T1:
        return left.copy(), right.copy(), 0

    # 2. 记录尚未参与交换的系数位置
    unused = np.arange(M)

    # 交换不改变均值和方差，因此这个分母保持不变
    denom = np.linalg.norm(A - A.mean()) * np.linalg.norm(B - B.mean())

    # 3. 逐步交换 DCT 系数
    for step in range(M // 2):
        a = A[unused]
        b = B[unused]

        # 所有候选位置对对应的公式 (20) 左侧
        product = (a[:, None] - a[None, :]) * (
            b[:, None] - b[None, :]
        )

        # 只保留 m < n 且满足公式 (20) 的位置对
        valid = np.triu(product > 0, k=1)

        if not np.any(valid):
            raise RuntimeError("找不到满足条件的系数对")

        # 论文没有规定如何在有效位置对中进行选择。
        # 这里选择预计最接近目标相关系数的交换。
        desired = (rho - T1) * denom
        score = np.where(
            valid, np.abs(product - desired), np.inf
        )

        i, j = np.unravel_index(np.argmin(score), score.shape)
        m, n = int(unused[i]), int(unused[j])

        # 4. 左右声道交替交换
        if step % 2 == 0:
            A[m], A[n] = A[n], A[m]
        else:
            B[m], B[n] = B[n], B[m]

        # 已使用的位置不再参与后续交换
        unused = unused[(unused != m) & (unused != n)]

        # 5. 重新计算 LCBC
        rho = float(np.corrcoef(A, B)[0, 1])

        print(
            f"第 {step + 1} 次交换："
            f"位置 {m}, {n}，LCBC={rho:.6f}"
        )

        if rho <= T1:
            # 6. 还原完整 DCT 系数并执行 IDCT
            X_left[:M] = A
            X_right[:M] = B

            left_new = paper_idct(X_left)
            right_new = paper_idct(X_right)

            return left_new, right_new, step + 1

    raise RuntimeError("交换次数达到上限，仍未满足阈值")


# ---------- 单帧测试 ----------


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]

    audio, sr = sf.read(
        BASE_DIR / "data" / "test.wav",
        dtype="float64"
    )

    L = round(sr / 10)

    left = audio[:L, 0].copy()
    right = audio[:L, 1].copy()

    print("嵌入前 LCBC：", calculate_lcbc(left, right))

    left_new, right_new, swaps = embed_bit_one(left, right)

    rho_after = calculate_lcbc(left_new, right_new)

    print("\n========== 实验结果 ==========")
    print("交换次数：", swaps)
    print("嵌入后 LCBC：", round(rho_after, 6))
    print("是否满足 rho <= 0.8：", rho_after <= 0.8)

