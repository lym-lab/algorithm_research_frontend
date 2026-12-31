# 权重占位说明（F0 合成匿名化）

权重不进 Git，所以这里没有 `models/` 和 `SA-toolkit/` 目录，也没有放任何权重文件。运行前按下面的层级自己建目录、放权重，`f0anon/config.py` 以本目录为根解析路径：

```text
algorithms/group_lcxzhy_f0_anonymization/
├── models/
│   ├── f0_regressor_prevq.pt                                       0.6 MB   本组自训 F0 回归器
│   └── spkrec-ecapa-voxceleb/                                       85 MB   SpeechBrain ECAPA，仅算余弦相似度
└── SA-toolkit/
    ├── satools/                                                              SA-toolkit 源码包
    └── egs/
        ├── asr/librispeech/exp/chain/bn_tdnnf_600h_vq_64/final.pt            64 MB   ASR-BN（冻结）
        └── vc/libritts/exp/hifigan_bn_tdnnf_600h_vq_48_v1/final.pt          124 MB   HiFi-GAN（冻结）
```

两份 B6 权重来自 SA-toolkit，目录层级是其内部相对定位约定，不要改；`satools/` 与 `egs/` 下的其他文件（`conf.pt`、`*.py`、`*.yaml` 等）属于源码包本身，放权重时一起带上。

下载来源、版本与 sha256 校验值统一记在仓库的 [docs/weights.md](../../docs/weights.md)。不要用 `git add -f` 把这里的权重提交进仓库。
