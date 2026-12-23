# A095 复现说明

> 归档说明：本文件命令以 fork 仓库根目录为当前目录，路径已改为 `algorithms/a095/...` 与
> `<本仓库根目录>`。模型权重、HF 缓存与实验 raw/audio 数据不随仓库分发，需按 §4 自行下载；
> 封存证据保持原字节，其中的主机绝对路径为历史记录。

本文件面向队友与评阅人，说明如何从一台新的 CPU 机器重建本项目环境、重跑官方
A095 推理、正式 30 条实验、平台服务与前端。所有命令均已在原 ECS CPU 实例实际使用；
重跑请使用新的 `--run-id`，不要覆盖 `formal30_20261121_cpu`。

## 1. 复现范围

- 官方方法：Seed-VC V2 + A095 Projected CFG（`smooth21`、`global`、`token`）；
- 官方代码：`voice-anon-simple/Projected CFG Anonymization/`（含 `inference_v2.py`、
  `modules/v2/`、`run.sh`、`configs/v2/vc_wrapper.yaml`）；
- 官方权重：公开预训练权重，未修改；
- 本项目新增：CPU 适配、批量实验框架、CAM++/ECAPA/WER/削波指标、FastAPI 服务、
  课程平台前端接入；
- 不包含：模型训练/微调、主观听测、ASV EER 协议、GPU 性能结论。

## 2. 硬件与系统

正式实验环境：8 vCPU、约 15.6 GB 内存、无 GPU。4 秒服务推理峰值 RSS 约 2.45 GB；
正式实验单条峰值约 2.9 GB。建议至少 8 GB 内存与 10 GB 磁盘（权重约 4 GB）。

系统包：`python3.10`、`python3.10-venv`、`ffmpeg`（系统包或 `.venv/bin/ffmpeg`）。
本机 Python 3.10、torch 2.4.0+cpu、OMP/MKL 各 2 线程。

## 3. Python 环境

```bash
cd algorithms/a095
python3.10 -m venv .venv

# CPU 主机
.venv/bin/pip install torch==2.4.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cpu

# 官方仓库依赖 + 实验框架依赖
.venv/bin/pip install -r "voice-anon-simple/Projected CFG Anonymization/requirements.txt"
.venv/bin/pip install -r experiments/requirements.txt
```

CPU 适配（已写入代码，重装环境无需再次修改）：

- HuBERT 在 CPU 上默认 float32（GPU 仍为 bfloat16，可用 `A095_SSL_DTYPE=bfloat16`
  回退官方 CPU 行为）；
- BigVGAN 增加 `clamp_output` 诊断开关，默认保持官方 clamp 行为；
- 差异全文见 `work/evidence/delivery/reproduction/cpu_patches.diff`。

## 4. 权重与缓存

官方权重不在 git 中。需要准备：

| 位置 | 内容 | 大小 |
| --- | --- | --- |
| `~/.cache/huggingface/hub`（或 `HF_HOME`） | Seed-VC V2 / A095 / HuBERT 缓存 | 约 3.1 GB |
| `voice-anon-simple/Projected CFG Anonymization/pretrained/` | 官方 `pretrained` 权重 | 约 856 MB |
| `work/experiments/models/whisper-small.en/` | WER 模型 | 约 926 MB |
| `work/experiments/models/ecapa-voxceleb/` | 第二说话人模型 | 约 86 MB |

下载脚本（本机通过 `hf-mirror.com`）：

```bash
cd algorithms/a095
bash experiments/scripts/fetch_whisper_small_en.sh
bash experiments/scripts/fetch_ecapa_voxceleb.sh
bash experiments/scripts/fetch_librispeech_dev_clean.sh
```

官方模型可运行（在官方代码目录内）：
`cd "algorithms/a095/voice-anon-simple/Projected CFG Anonymization" && bash download_models.sh`；
历史实验还使用了 `work/scripts/download_remaining.sh`（补充下载 ASTRAL/CAM++/BigVGAN/HuBERT 到 HF 缓存或 `pretrained/`）；
若无法访问 Hugging Face，设置 `HF_ENDPOINT=https://hf-mirror.com`。

权重清单与哈希：`work/evidence/delivery/weights-inventory.txt`、
`work/evidence/delivery/reproduction/source_sha256.txt`。

## 5. 数据准备

正式集协议 `formal30`：

```bash
cd algorithms/a095/experiments
../.venv/bin/python -m a095_experiments.cli prepare-data \
  --protocol formal30 --data-dir ../work/experiments/data_formal
```

产物：

- 30 条 LibriSpeech dev-clean 完整句，15 男/15 女、30 名不同说话人，6.77–7.26 秒；
- 10 条随机 AR 目标池（5 男/5 女），按 `seed:source_id` 固定抽取；
- `manifest.json` 记录来源、sha256、选择规则与许可证。

当前正式清单 sha256：`cad693aefc8069154ef352b04e88467fc8c0264a63a8372fa307393fd7bf4e4d`。
若清单变化，不要与旧 run 的数字直接比较。

## 6. 单条官方管线复现

最直接的方式是官方 `run.sh`（当前展示样例：4.005 s LibriSpeech 女声 + 女性 AR 参考）：

```bash
cd "algorithms/a095/voice-anon-simple/Projected CFG Anonymization"
SOURCE_AUDIO="../../../../public/samples/a095_voice_anonymization/input.wav" \
AR_TARGET_AUDIO="../../platform/service/assets/ar_reference_female_4s.wav" \
PROJECTION_PRESET=smooth21 DIFFUSION_STEPS=30 \
OUTPUT_DIR="../../work/outputs/run_smooth21_sample" \
  bash run.sh
```

本项目封装脚本（自动定位归档根目录、默认使用展示样例与女性 AR 参考）：
`work/scripts/run_smooth21_4s.sh`。历史离线复现产物（2026-11-17，旧 4 秒男声样例）保存在
`work/evidence/delivery/reproduction/run_smooth21_4s_v2/`（CAM++ 0.275995、输出 6.56 秒），
与旧平台服务 job `f998d8bf7543`（0.324211、5.074 秒）不是逐字节可复现关系：AR 与扩散
采样未固定随机种子。2026-12-22 展示样例真实推理（job `9d02acef0b67`，CAM++ 0.129394、
输出 7.129 s）见仓库根目录 `public/samples/a095_voice_anonymization/`。

## 7. 正式 30 条实验

```bash
cd algorithms/a095/experiments

# 9 方法 × 30 样本；CPU、30 步、seed 1234、3 workers × 2 threads
../.venv/bin/python -m a095_experiments.cli run \
  --data-dir ../work/experiments/data_formal \
  --methods-config configs/methods_formal.json \
  --methods original,seedvc,global,token,smooth21,rt_smooth21_fixed,rt_only,nort_cfg,nort_smooth21 \
  --device cpu --steps 30 --seed 1234 --workers 3 --threads 2 --timeout 2400 \
  --run-id <new_run_id>
```

- 同一 `--run-id` 重跑默认跳过已成功的记录，失败项重试；不要复用
  `formal30_20261121_cpu`；
- `Original` 是源文件逐字节复制，不推理；
- 单条 178–240 秒，全量约 3–5 小时（CPU）。

指标、削波、报告、分析、基线审计：

```bash
../.venv/bin/python -m a095_experiments.cli metrics --run-dir ../work/experiments/results/<new_run_id>
../.venv/bin/python -m a095_experiments.cli clip-study --run-dir ../work/experiments/results/<new_run_id> \
  --methods global,smooth21 --per-gender 3 --workers 2
../.venv/bin/python -m a095_experiments.cli report --run-dir ../work/experiments/results/<new_run_id>
../.venv/bin/python -m a095_experiments.cli analyze --run-dir ../work/experiments/results/<new_run_id>
../.venv/bin/python -m a095_experiments.cli audit-baseline \
  --data-dir ../work/experiments/data_formal \
  --steps 5 --samples-per-gender 1 --workers 3
```

CLI/API 细节见 `experiments/INTERFACE.md`；方法与指标定义见 `experiments/README.md`。
单元测试：

```bash
cd algorithms/a095/experiments
../.venv/bin/python -m unittest discover -s tests -v   # 24/24 通过
```

测试需在 `experiments/` 目录运行，否则 `a095_experiments` 不在导入路径。

## 8. 平台服务与前端

### 8.1 服务

```bash
cd algorithms/a095/platform/service
cp .env.example .env        # 按需修改 A095_ROOT / CORS / 限值
./start.sh                  # 默认 127.0.0.1:8000，1 worker
curl -s http://127.0.0.1:8000/healthz
```

服务启动时会检查官方代码、配置、AR 参考、venv 与 CAM++ 脚本；缺失则拒绝启动。
接口契约见 `platform/API.md`。

### 8.2 前端

```bash
cd <本仓库根目录>
npm ci
npm test                    # 6/6：方法 JSON 校验、默认值、multipart 适配
npm run build               # 产物 dist/
npm run preview -- --host 127.0.0.1 --port 4174
```

方法页：<http://127.0.0.1:4174/#/methods/a095_voice_anonymization>。
方法 JSON 的 `adapter.endpoint` 默认为 `http://127.0.0.1:8000/process`；部署到
公网前缀时修改 `public/methods/a095_voice_anonymization.json` 的 `adapter.endpoint`
并重新构建。

### 8.3 端到端验证脚本

```bash
cd algorithms/a095
# 仅健康检查（不触发推理）
.venv/bin/python platform/scripts/verify_e2e.py --health-only

# 直接按平台协议发真实请求（会等待 CPU 推理）
.venv/bin/python platform/scripts/verify_e2e.py --audio <本仓库根目录>/public/samples/a095_voice_anonymization/input.wav

# 平台前端契约测试与构建（在 fork 仓库根目录 <本仓库根目录>）
npm test && npm run build
```

2026-12-16 的端到端与前端契约验证封存证据见 `work/evidence/acceptance_20261216/`。

## 9. 校验与预期结果

```bash
cd algorithms/a095
sha256sum -c ARCHIVE_SHA256SUMS

(cd work/evidence/acceptance_20261216 && sha256sum -c checksums.sha256)   # 7/7
(cd work/evidence/delivery && sha256sum -c checksums.sha256)             # 68/68
# formal30_20261121_cpu 为精选子集：checksums.sha256 保留原始 203 项封存清单，
# 已收录的 90 个文件与清单逐项一致（校验命令见 README.md）
```

正式 run 的判定（`analysis/completeness.json`）：

- 期望 270 对（240 推理 + 30 Original），成功 270，无重复/缺失/未解决失败；
- 20/20 检查 PASS；基线审计 12/12 PASS；
- Smooth-21 vs Seed-VC Baseline：CAM++ −0.044、ECAPA +0.004、WER +0.021、
  语料 WER +0.017；投影项使 CAM++ 升高；削波控制无隐私/内容收益。
  这些是当前配置下的真实结果，重跑会因随机性略有不同。

## 10. 重跑注意事项

1. **不要覆盖历史结果**：使用新 `--run-id`；`formal30_20261121_cpu` 及其证据包
   是交付基准。
2. **随机性**：AR 与扩散采样均未固定随机种子；同一输入不同次输出时长与相似度
   会变化，不能逐字节比较。
3. **离线**：runner 默认设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；
   迁移机器需同时迁移 HF 缓存与 `pretrained/`。
4. **CPU 并发**：服务只能 1 worker；实验 runner 用 3 workers × 2 threads，
   以 15 GB 内存为前提。不要同时跑服务与批量实验。
5. **采样率**：输出固定 22050 Hz；早期削波变体曾误写 24000 Hz，已修复并重做，
   正式批量不受影响（见个人模块报告 §2.5）。
6. **缓存位置随用户**：用 systemd `User=a095` 启动时必须让该用户可读 HF 缓存，
   或在 `.env`/unit 中设置 `HF_HOME`。
7. **平台方法 JSON 与 `dist/`**：修改方法 JSON 或 endpoint 后必须重新构建，
   否则预览仍是旧内容。