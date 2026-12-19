
import numpy as np
from paper_dct import paper_dct


def calculate_lcbc(left, right, gamma=0.136):
    """
    计算左右声道在 DCT 域中的 Pearson 相关系数。
    对应论文第 3.1 节公式 (3)～(7)。
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)

    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("左右声道必须为一维数组")

    if len(left) != len(right):
        raise ValueError("左右声道长度不一致")

    if not 0 < gamma <= 1:
        raise ValueError("gamma 参数必须位于 (0, 1]")

    L = len(left)
    M = int(np.floor(gamma * L))

    if M < 2:
        raise ValueError("DCT 系数数量不足")

    # 对左右声道分别进行 DCT
    X_left = paper_dct(left)
    X_right = paper_dct(right)

    # 选取前 M 个 DCT 系数
    a = X_left[:M]
    b = X_right[:M]

    # 避免静音等特殊情况导致除零
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        raise ValueError("该帧 DCT 系数方差过小")

    # Pearson 相关系数
    rho = np.corrcoef(a, b)[0, 1]

    return float(rho)
