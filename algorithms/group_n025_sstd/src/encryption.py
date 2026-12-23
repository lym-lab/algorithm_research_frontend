
import numpy as np


def grp_permutation(image, key):
    """GRP 比特置乱，对应论文公式（7）。"""

    image = np.asarray(image, dtype=np.uint8)

    bits = np.unpackbits(
        image[..., None], axis=-1
    )

    control_bits = np.unpackbits(
        np.array([key], dtype=np.uint8)
    )

    # 控制位为1：按原顺序进入左组
    left = np.where(control_bits == 1)[0]

    # 控制位为0：按逆序进入右组
    right = np.where(control_bits == 0)[0][::-1]

    order = np.concatenate([left, right])

    permuted_bits = bits[..., order]

    return np.packbits(
        permuted_bits, axis=-1
    )[..., 0]


def ungrp_permutation(image, key):
    """逆GRP置乱，恢复像素原始比特顺序。"""

    image = np.asarray(image, dtype=np.uint8)

    bits = np.unpackbits(
        image[..., None], axis=-1
    )

    control_bits = np.unpackbits(
        np.array([key], dtype=np.uint8)
    )

    left = np.where(control_bits == 1)[0]
    right = np.where(control_bits == 0)[0][::-1]

    order = np.concatenate([left, right])

    inverse_order = np.argsort(order)

    restored_bits = bits[..., inverse_order]

    return np.packbits(
        restored_bits, axis=-1
    )[..., 0]


def encrypt(image, key1, key2):
    """GRP置乱 + XOR加密，对应公式（7）（8）。"""

    permuted = grp_permutation(image, key1)

    encrypted = np.bitwise_xor(permuted, key2)

    return encrypted


def decrypt(image, key1, key2):
    """XOR解密 + 逆GRP置乱。"""

    permuted = np.bitwise_xor(image, key2)

    restored = ungrp_permutation(permuted, key1)

    return restored
