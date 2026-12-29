# DiffAnon-Extended 算法源码

本目录包含课程平台中 `group_019_diffanon` 方法的完整 Python 实现和 HTTP 适配层。仓库根 README 负责平台演示流程，本文件说明算法训练、离线推理与模型准备。

## 目录

- `diffanon/`：codec、MPM、说话人编码、扩散模型、层级控制、泄露归因和对话控制。
- `anonymize_wav.py`：单段 WAV 端到端匿名化。
- `anonymize_dialogue.py`：长音频分块和跨话轮匿名化。
- `train.py`、`pretrain_frontends.py`、`extract_features.py`：训练与缓存入口。
- `train_leakage_probe.py`、`analyze_prosody_leakage.py`：身份泄露探针与归因。
- `server.py`：课程前端使用的同步 HTTP 服务。
- `prepare_models.py`、`models_manifest.json`：模型复制/下载与 SHA-256 校验。
- `smoke_test.py`：CPU 合约测试。

## 安装

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[service,dev]"
```

可选安装本地 wav2vec 2.0/HuBERT 支持：

```bash
python -m pip install -e ".[ssl]"
```

## 模型准备

成果 PR 不提交 checkpoint。本地演示使用以下五个经过哈希固定的文件：

```text
models/base/codec.pt
models/base/mpm.pt
models/base/speaker.pt
models/base/diffusion.pt
models/base/pseudo_pool.npz
```

从独立整理版的 `synthetic_demo` 复制：

```bash
python prepare_models.py --source /path/to/DiffAnon-Extended/synthetic_demo
python prepare_models.py --check
```

或者用 `--base-url` 从 GitHub Release 下载。脚本会拒绝大小或 SHA-256 与 `models_manifest.json` 不一致的文件。

## HTTP 服务

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

- `GET /health`：检查方法 ID、模型版本和五个模型文件。
- `POST /process`：接收 `audio`、`method_id`、`parameters`，同步生成 WAV。
- `GET /files/{job_id}/{filename}`：读取匿名 WAV 或本次 JSON 报告。

可用环境变量：

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DIFFANON_MODEL_DIR` | `models/base` | 模型目录 |
| `DIFFANON_OUTPUT_DIR` | `outputs` | 临时结果目录 |
| `DIFFANON_DEVICE` | 自动检测 | `cpu` 或 `cuda` |
| `DIFFANON_TIMEOUT_SECONDS` | 900 | 单次子进程超时 |
| `DIFFANON_OUTPUT_TTL_SECONDS` | 3600 | 结果保留时间 |
| `DIFFANON_MAX_CONCURRENCY` | 1 | 最大同时推理数 |
| `DIFFANON_CORS_ORIGINS` | 两个本地 5173 来源 | 逗号分隔的前端来源 |

## 离线推理

```bash
python anonymize_wav.py \
  --source source.wav \
  --pseudo-pool models/base/pseudo_pool.npz \
  --codec models/base/codec.pt \
  --mpm models/base/mpm.pt \
  --speaker models/base/speaker.pt \
  --diffusion models/base/diffusion.pt \
  --prosody-guidance 0.5 --steps 32 --seed 23 \
  --output anonymous.wav
```

从零复跑合成实验：

```bash
python run_synthetic_experiment.py --output work/synthetic_run_repro
```

三项扩展的完整命令见仓库根目录下的 `docs/group_019_diffanon/`。随附小模型和样例用于课程机制验证；真实语音隐私评估应使用正式语料与独立 ASV、ASR 和听测协议。
