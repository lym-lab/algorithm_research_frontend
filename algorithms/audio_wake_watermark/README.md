# audio_wake_watermark · WAKE 音频后置水印复现

对应论文：*WAKE: Watermarking Audio with Key Enrichment*（Interspeech 2025，arXiv:2506.05891）
官方仓库：<https://github.com/thuhcsi/WAKE>

本目录是课程平台接入所需的算法代码与 HTTP 服务。模型结构与官方实现逐行对齐：
STFT 参数 `n_fft=1000, hop_length=400, center=True`，8 个可逆 INN 块（key 每 bit 控制一块），
Predictive Module（8 个残差块），`watermark_fc: Linear(32→16000)`，判别器为等价实现。
参数量 2,739,602。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `wake_core.py` | 模型结构、STFT/iSTFT、INN、Predict Module、Mel 损失与 checkpoint 加载 |
| `attacks.py` | 纯 torch 实现的 9 类编辑攻击（UD/RN/PN/LF/HF/BF/BA/DA/SA） |
| `service.py` | 课程平台 multipart HTTP 接口（`/api/course/process`），结果内存缓存 |
| `wake_cli.py` | 命令行嵌入 / 提取工具，便于脱离平台复测 |
| `train_toy.py` | CPU 冒烟训练脚本；权重不随仓库提交 |
| `verify_roundtrip.py` | 结构自检：用编码端真实冗余流做 oracle 解码，绕过未训练的 Predict Module |
| `requirements.txt` | Python 依赖 |

## 权重准备

仓库 `.gitignore` 排除 `*.pt`，本目录不含模型权重。两种获取方式：

1. **本地训练冒烟权重**（无 GPU 可跑，约 15–25 分钟，仅用于链路验证）：

   ```bash
   python3 train_toy.py --data synth --steps 400 --bs 1 --lr 1e-5 --gan 0 \
           --out checkpoints/wake_toy.pt
   ```

2. **官方权重**：官方仓库未随代码发布 checkpoint。待官方 `ckpt/model.ckpt` 发布后放到
   `checkpoints/` 即可，`load_generator_from_ckpt()` 同时兼容官方 lightning ckpt、裸 state_dict
   和本目录训练脚本保存的 dict，无需改代码。

## 启动服务

```bash
pip install -r requirements.txt
python3 service.py --ckpt checkpoints/wake_toy.pt --port 8766
```

就绪检查：<http://127.0.0.1:8766/api/course/info>，返回 `ok: true` 即模型加载完成。

接口协议与仓库 `docs/算法接入规范.md` 一致：`POST multipart/form-data`，字段 `input_file`、
`method_id`、`parameters`（JSON 字符串）。返回 `artifacts` 列表，音频为 WAV，报告为 JSON。

## 命令行复测

```bash
# 嵌入
python3 wake_cli.py embed --in <input.wav> --out outputs/wm.wav \
        --payload 10110011100011110000111100001111 --key 1,9,3,4,5,6,2,8

# 正确 key 提取
python3 wake_cli.py extract --in outputs/wm.wav \
        --payload 10110011100011110000111100001111 --key 1,9,3,4,5,6,2,8

# 错钥对照
python3 wake_cli.py extract --in outputs/wm.wav \
        --payload 10110011100011110000111100001111 --wrong-key 9,8,7,6,5,4,3,2
```

## 已知限制（如实记录）

- 本次未使用训练充分的官方权重；随附冒烟权重 `step=100`，解码 BER 接近随机水平（约 0.5），
  SNR/PESQ 仅反映扰动幅度，**不能作为水印鲁棒性结论**。
- 本次未运行或训练完整规模实验；未提供可核验的 GPU 型号、最低显存与完整耗时数值。
- 论文 TFG 相关实验不在本次复现范围。
- 音频统一重采样到 16 kHz、单声道，按 1 秒分块处理；服务端结果只存内存，最长 15 分钟、
  最近 16 批，关闭服务即清空。
