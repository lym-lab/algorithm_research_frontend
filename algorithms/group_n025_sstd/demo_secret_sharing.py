
from pathlib import Path
from itertools import combinations

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.encryption import encrypt, decrypt
from src.secret_sharing import (
    split_secret,
    recover_secret
)


# 项目根目录
root = Path(__file__).resolve().parent

# 读取原始水印
original = np.array(
    Image.open(
        root / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

# 实验参数
key1 = 173
key2 = 91
k = 2
n = 4

# 第一阶段：GRP + XOR
encrypted = encrypt(original, key1, key2)

# 第二阶段：Shamir秘密共享
shares = split_secret(
    encrypted,
    k=k,
    n=n,
    seed=42
)

# 第三阶段：使用份额1和份额3恢复
recovered_secret = recover_secret(
    shares[[0, 2]],
    indices=[1, 3],
    k=k
)

# 第四阶段：解密恢复原始水印
assert np.array_equal(
    encrypted, recovered_secret
), "秘密共享恢复错误"

recovered = decrypt(
    recovered_secret.astype(np.uint8),
    key1,
    key2
)

# 检查恢复结果
success = np.array_equal(
    original, recovered
)

print("=" * 50)
print("SS-TD Shamir秘密共享实验")
print("=" * 50)

print("水印尺寸：", original.shape)
print("秘密共享门限：", (k, n))
print("份额数组尺寸：", shares.shape)
print("份额最小值：", shares.min())
print("份额最大值：", shares.max())
print("秘密共享恢复成功：", success)

assert success, "原始水印恢复失败"

# 验证所有两份份额的组合
print("\n验证全部合法份额组合：")

for pair in combinations(range(n), k):

    indices = [i + 1 for i in pair]

    restored = recover_secret(
        shares[list(pair)],
        indices,
        k=k
    )

    correct = np.array_equal(
        restored, encrypted
    )

    print(f"份额 {indices}：{correct}")

    assert correct

# 验证份额不足时接口拒绝恢复
try:
    recover_secret(
        shares[[0]],
        indices=[1],
        k=k
    )
except ValueError as error:
    print("\n单份额测试：", error)
else:
    raise AssertionError("未正确拒绝不足的份额")

# 创建结果目录
output_dir = (
    root / "results" / "secret_sharing"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# 保存完整秘密份额
np.save(
    output_dir / "shares.npy",
    shares
)

Image.fromarray(original).save(
    output_dir / "original.png"
)

Image.fromarray(encrypted).save(
    output_dir / "encrypted.png"
)

Image.fromarray(recovered).save(
    output_dir / "recovered.png"
)

for i in range(n):
    Image.fromarray(shares[i]).save(
        output_dir / f"share_{i+1}.png"
    )

# 绘制实验对比图
fig, axes = plt.subplots(
    2, 4, figsize=(14, 7)
)

images = [
    original,
    encrypted,
    recovered,
    np.abs(
        original.astype(np.int16)
        - recovered.astype(np.int16)
    ),
    shares[0],
    shares[1],
    shares[2],
    shares[3]
]

titles = [
    "Original",
    "Encrypted",
    "Recovered",
    "Recovery Error",
    "Share 1",
    "Share 2",
    "Share 3",
    "Share 4"
]

for ax, img, title in zip(
    axes.ravel(), images, titles
):
    ax.imshow(
        img,
        cmap="gray",
        vmin=0,
        vmax=256
    )

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    output_dir / "sharing_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n全部秘密共享测试通过！")
print("实验结果保存位置：", output_dir)

plt.show()
