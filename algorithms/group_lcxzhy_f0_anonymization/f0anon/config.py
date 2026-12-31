# -*- coding: utf-8 -*-
"""路径配置：全部相对本包根目录解析，整个文件夹可拷到任意位置。"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")

# 自训练 F0 回归器（YAAPT 标签，12k 步；B6 基模 VQ 前 256 维瓶颈 + 目标说话人 247 维 one-hot）
F0_CKPT = os.path.join(MODELS_DIR, "f0_regressor_prevq.pt")
# BN 特征：来自 SA-toolkit B6 ASR-BN 提取器（bn_tdnnf_600h_vq_64）VQ 量化前的 256 维瓶颈
# （提取逻辑见 features.PreVQBNExtractor，权重在 SA-toolkit 内，无需单独模型目录）
# 说话人嵌入：ECAPA-TDNN（192 维），仅用于报告源/匿名说话人余弦相似度
ECAPA_DIR = os.path.join(MODELS_DIR, "spkrec-ecapa-voxceleb")

# SA-toolkit：源码包 + 两个推理权重（目录层级是其内部相对定位约定，勿改）
SA_DIR = os.path.join(ROOT, "SA-toolkit")
SA_PKG_ROOT = os.path.join(SA_DIR, "satools")
SA_YAAPT_DIR = os.path.join(SA_PKG_ROOT, "satools", "hifigan")
HIFIGAN_CKPT = os.path.join(
    SA_DIR, "egs", "vc", "libritts", "exp",
    "hifigan_bn_tdnnf_600h_vq_48_v1", "final.pt",
)

SR = 16000
HOP = 160  # 10 ms
F0_MIN = 50.0
F0_MAX = 600.0
