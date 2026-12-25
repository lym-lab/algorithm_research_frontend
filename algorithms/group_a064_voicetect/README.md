# group_a064_voicetect —— 算法代码说明

第A064组「基于 VoiceTect 的语音保护」的服务端实现。论文与方法说明见[仓库根目录 README](../../README.md)，平台侧配置见 [`public/methods/group_a064_voicetect.json`](../../public/methods/group_a064_voicetect.json)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `core.py` | 算法主体：音频读写、CREPE 音高置信度、三项损失、L∞ 投影 PGD、指标计算、单例引擎 |
| `main.py` | FastAPI 服务：`POST /process`、`GET /health`、`/files` 结果目录、统一错误出口、排队与清理 |
| `selftest.py` | 不起服务，直接跑一条音频，打印指标（排环境问题首选） |
| `requirements.txt` | 依赖，含 `numpy==1.26.4` / `torch==2.3.1` 等硬约束及原因注释 |
| `.env.example` | 服务环境变量样例（复制为 `.env` 供 systemd 读取） |
| `deploy/` | systemd 单元、Nginx 站点、两台机器的安装脚本、部署手册 |

## 算法流程

```
读音频 → 混单声道 → 重采样 16 kHz → 归一化到 [-1,1] 并保留 peak
  → 补零到 chunk_frames*hop 的整数块（关键：让每个分块恒为 [401,1024]）
  → δ ← 0（参数，requires_grad）
  → 100 次：x = clamp(orig + δ, 0, 1)
        conf = CREPE(x)                          # 权重冻结
        L = softplus(-conf_voiced)              # 压低音高置信度
          + λ_e * Var(RMS_voiced)               # 抹平有话帧能量起伏
          + λ_s * 多尺度 STFT 相对谱偏差         # 约束听感
        δ ← Adam 更新后 L∞ 投影到 [-ε, +ε]
  → 去掉补齐部分（valid_frames = (valid_len-1024)//160+1）
  → 写 16 kHz WAV + report.json（SNR / LSD / 置信度 / 有话帧 / max_delta）
```

超参默认：`ε=8/255`、`iters=100`、`lr=5e-4`、`τ=0.3`、`α=1.0`、`λ_energy=0.2`、`λ_stft=0.2`、`chunk_frames=400`、`window=1024`、`hop=160`。

## 两个工程要点

1. **分块形状恒定**：CREPE 在 cuDNN 上按张量形状做算法选择。若最后一个分块比其他块短，形状变化会触发重新启发式调优，实测每迭代 ~3 s；把所有块补齐成同一形状后降到 ~0.25 s。补齐部分用 `valid_frames` 在算指标和写文件时切掉。
2. **引擎单例 + 超参热替换**：CREPE full 权重 84.9 MB，每次请求重载既慢又抖显存。`VoiceTectEngine` 在启动时加载一次并预热，之后每次请求用 `dataclasses.replace` 换 ε / iters / λ，模型实例复用；内部用线程锁串行，配合 `main.py` 的 `Semaphore(1)` 保证单卡不并发抢占。

## 本地跑

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python selftest.py ../../public/samples/group_a064_voicetect/input.wav --iters 10
```

首次预热较慢（T4 约 79 s、4060 Laptop 约 44 s），是 cuDNN 定形状调优，只付一次。`--iters 100` 可复现 README 第 7 节的论文级指标。

## 部署

见 [`deploy/DEPLOY.md`](deploy/DEPLOY.md)；两台机器各有幂等脚本 `deploy/install_gpu.sh` 与 `deploy/install_gate.sh`。架构是门面机 Nginx 托管前端并把 `/api/` 反代到 GPU 机内网 8000，GPU 机不绑公网 IP。
