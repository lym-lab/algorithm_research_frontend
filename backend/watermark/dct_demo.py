# Historical orthonormal DCT example; production uses paper_dct.py.

import numpy as np
from scipy.fft import dct, idct

# 1. 模拟一小段音频采样
x = np.array([0, 1, 0, -1, 0, 1, 0, -1], dtype=float)

# 2. DCT：从时域采样得到余弦变换系数
X = dct(x, type=2, norm="ortho")

# 3. IDCT：从系数恢复原始采样
x_restored = idct(X, type=2, norm="ortho")

print("原始数据：", x)
print("DCT 系数：", np.round(X, 4))
print("恢复数据：", np.round(x_restored, 4))

error = np.max(np.abs(x - x_restored))
print("最大恢复误差：", error)
