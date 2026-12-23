
import numpy as np

# 有限域 GF(257)
P = 257


def split_secret(image, k=2, n=4, seed=None):
    """Shamir秘密共享：生成n个秘密份额。"""

    if not 2 <= k <= n < P:
        raise ValueError("秘密共享门限参数不合法")

    secret = np.asarray(image, dtype=np.int64)

    if np.any(secret < 0) or np.any(secret >= P):
        raise ValueError("秘密像素超出有限域范围")

    rng = np.random.default_rng(seed)

    # 为每个像素生成k-1个随机系数
    coefficients = rng.integers(
        0,
        P,
        size=(k - 1, *secret.shape)
    )

    shares = []

    # 构造n个秘密份额
    for x in range(1, n + 1):
        y = secret.copy()

        for j in range(1, k):
            y = (
                y
                + coefficients[j - 1]
                * pow(x, j, P)
            ) % P

        shares.append(y.astype(np.uint16))

    return np.stack(shares)


def recover_secret(shares, indices, k=2):
    """利用有限域Lagrange插值恢复秘密。"""

    shares = np.asarray(shares, dtype=np.int64)
    xs = [int(x) for x in indices]

    if len(xs) < k:
        raise ValueError("份额数量不足，无法恢复秘密")

    if len(shares) != len(xs):
        raise ValueError("份额数量和编号数量不一致")

    if len(set(xs)) != len(xs):
        raise ValueError("份额编号不能重复")

    if any(x <= 0 or x >= P for x in xs):
        raise ValueError("份额编号超出有限域范围")

    secret = np.zeros_like(
        shares[0], dtype=np.int64
    )

    for i, xi in enumerate(xs):

        numerator = 1
        denominator = 1

        for j, xj in enumerate(xs):

            if i != j:
                numerator = (
                    numerator * (-xj)
                ) % P

                denominator = (
                    denominator * (xi - xj)
                ) % P

        # 有限域中的乘法逆元
        inverse = pow(denominator, -1, P)

        weight = (
            numerator * inverse
        ) % P

        secret = (
            secret + shares[i] * weight
        ) % P

    return secret.astype(np.uint16)
