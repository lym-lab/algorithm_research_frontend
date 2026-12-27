# 模型权重说明

模型权重合计约 2.04 GB，未直接放入 Git 仓库，请从百度网盘下载 `RW-VoiceShield_weights.zip` 并在项目根目录解压：

- 下载链接：https://pan.baidu.com/s/1Un8GcALI25l_y9SH0ZqwYQ?pwd=hjxw
- 提取码：`hjxw`

解压后 `weights/` 目录结构应如下：

```text
weights/
├── pretrained_bak_5805000.pt      # FreeVC 说话人编码器 (~16 MB)
├── freevc.pth                     # FreeVC 解码器 (~451 MB)
├── WavLM-Large.pt                 # WavLM-Large 内容编码器 (~1.2 GB)
├── pcs_w_best.pt                  # 白盒 CS Wave-U-Net (~77 MB)
├── pmse_w_best.pt                 # 白盒 MSE Wave-U-Net (~77 MB)
├── pcs_b_best.pt                  # 黑盒 CS Wave-U-Net (~77 MB)
├── proxy_vctk_log_best.pt         # VCTK 黑盒代理模型 (~21 MB)
├── eot_pcs_w_best.pt              # 改进版 EoT Wave-U-Net (~77 MB)
└── ecapa_source/                  # SpeechBrain ECAPA-TDNN (~85 MB)
    ├── hyperparams.yaml
    ├── embedding_model.ckpt
    ├── mean_var_norm_emb.ckpt
    ├── classifier.ckpt
    └── label_encoder.txt
```

在项目根目录运行校验脚本：

```bash
python verify_weights.py
```

提示全部通过后即可启动 `python app.py`。
