
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.encryption import encrypt, decrypt
from src.encryption import grp_permutation


# 项目根目录
root = Path(__file__).resolve().parent

# 读取原始水印
image_path = root / "data" / "watermarks" / "cameraman_64.png"

original = np.array(
    Image.open(image_path).convert("L")
)

# 固定实验密钥，便于复现
key1 = 173
key2 = 91

# GRP置乱
permuted = grp_permutation(original, key1)

# 加密
encrypted = encrypt(original, key1, key2)

# 正确密钥解密
recovered = decrypt(encrypted, key1, key2)

# 错误密钥解密
wrong_recovered = decrypt(encrypted, key1, 92)

# 验证恢复是否正确
success = np.array_equal(original, recovered)

print("=" * 50)
print("SS-TD GRP + XOR 实验")
print("=" * 50)

print("水印尺寸：", original.shape)
print("GRP密钥：", key1)
print("XOR密钥：", key2)
print("正确密钥恢复结果：", success)
print("错误密钥恢复结果：",
      np.array_equal(original, wrong_recovered))

assert success, "解密恢复失败！"

# 创建结果保存目录
output_dir = root / "results" / "encryption"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存实验图片
Image.fromarray(original).save(
    output_dir / "original.png"
)

Image.fromarray(permuted).save(
    output_dir / "permuted.png"
)

Image.fromarray(encrypted).save(
    output_dir / "encrypted.png"
)

Image.fromarray(recovered).save(
    output_dir / "recovered.png"
)

Image.fromarray(wrong_recovered).save(
    output_dir / "wrong_key.png"
)

# 可视化对比
fig, axes = plt.subplots(1, 5, figsize=(15, 4))

images = [
    original,
    permuted,
    encrypted,
    recovered,
    wrong_recovered
]

titles = [
    "Original",
    "GRP Permutation",
    "Encrypted",
    "Recovered",
    "Wrong Key"
]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    output_dir / "encryption_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("实验图片保存位置：", output_dir)
print("GRP + XOR 加密解密测试通过！")

plt.show()
