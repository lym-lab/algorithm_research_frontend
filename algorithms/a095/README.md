# A095 语音匿名化（Projected CFG）· 算法归档

本目录是课程大作业 A095 的算法代码、复现脚本、服务实现与实验证据归档，随 fork 仓库的 `algorithms/a095/` 提交，对应平台方法 ID `a095_voice_anonymization`。

- 论文：Xiang Shi, Han Zhu, Ming Li, Xiaoxiao Miao. *Voice Anonymization Made Simple: Training-Free Anonymization with Projected Classifier-Free Guidance*. arXiv:2610.08276，<https://arxiv.org/abs/2610.08276>
- 官方代码：[`xs125-stack/voice_anon_simple`](https://github.com/xs125-stack/voice_anon_simple)（GPL-3.0，adapted from [Seed-VC](https://github.com/Plachtaa/seed-vc)），本地副本在 `voice-anon-simple/`
- 复现范围：官方 Seed-VC V2 + A095 Projected CFG（`smooth21` / `global` / `token`）CPU 推理、批量对比实验、FastAPI 推理服务与平台前端接入；**不训练、不微调、不改写论文算法**

## 归档说明

- 本目录由原 ECS 工作区（未随仓库分发）精简迁移而来，所有脚本与文档中的路径已改为相对 fork 仓库根目录的 `algorithms/a095/...`（或 `<本仓库根目录>`）。
- 模型权重、Hugging Face 缓存、原始音频/raw 波形与波形/频谱大图**不随仓库分发**；服务离线推理所需的 20 个权重/缓存文件可用 `work/scripts/fetch_weights.py` 一键下载并校验（见下文「权重、缓存与数据」）。权重原始清单（含历史主机路径）见 [`work/evidence/delivery/weights-inventory.txt`](work/evidence/delivery/weights-inventory.txt) 与 [`work/evidence/delivery/reproduction/source_sha256.txt`](work/evidence/delivery/reproduction/source_sha256.txt)。
- `work/evidence/` 下的封存证据保持原始字节与原始校验和（`acceptance_20261216` 7/7、`delivery` 68/68）；其中历史文档/JSON 含原主机绝对路径，仅作存档记录。`formal30_20261121_cpu` 封存全量 203 个文件（约 85.6 MB），本归档收录 92 个文本/表格/图文件（约 5.1 MB，省略 `raw/`、`audio/` 与波形/频谱大图），保留原始 203 项 `checksums.sha256`，已收录的 90 个受清单约束文件逐项一致。
- 本目录完整性见 [`ARCHIVE_SHA256SUMS`](ARCHIVE_SHA256SUMS)（覆盖本目录除清单自身外的全部 362 个文件，含本文件）。

## 1. 目录结构

| 路径 | 内容 |
| --- | --- |
| `README.md` | 本文件，归档入口 |
| [`PROJECT.md`](PROJECT.md) | 交付入口与结论边界 |
| [`REPRODUCTION.md`](REPRODUCTION.md) | 从零复现环境、数据、正式实验、服务与校验 |
| [`BROWSER_ACCEPTANCE.md`](BROWSER_ACCEPTANCE.md) | 浏览器人工验收步骤与记录表（人工项仍待完成） |
| [`METHOD_DISPLAY_AUDIT.md`](METHOD_DISPLAY_AUDIT.md) | 网页方法名称、权重来源、算法身份与结论审计 |
| [`docs/OFFICIAL_README.md`](docs/OFFICIAL_README.md) | 官方仓库 README 原文（保留署名） |
| [`experiments/`](experiments/README.md) | 批量实验框架：9 方法、可断点续跑、指标/报告/分析/审计 CLI（[INTERFACE.md](experiments/INTERFACE.md)） |
| [`platform/API.md`](platform/API.md) | FastAPI 服务接口契约 |
| [`platform/service/`](platform/service/start.sh) | FastAPI 同步推理服务（`app/`、`.env.example`、`requirements.txt`、`start.sh`、固定 AR 参考 `assets/ar_reference_female_4s.wav`） |
| [`platform/scripts/verify_e2e.py`](platform/scripts/verify_e2e.py) | 按平台协议直连服务的端到端验证脚本（支持 `--health-only`） |
| [`platform/deploy/`](platform/deploy/nginx-a095.conf.example) | nginx 与 systemd 部署示例（未启用，供参考） |
| [`voice-anon-simple/`](voice-anon-simple/NOTICE) | 官方代码副本（`Projected CFG Anonymization/`：`inference_v2.py`、`run.sh`、`configs/`、`modules/`，不含 `pretrained/` 权重） |
| [`work/scripts/eval_speaker.py`](work/scripts/eval_speaker.py) | CAM++ 说话人相似度指标 |
| [`work/scripts/run_smooth21_4s.sh`](work/scripts/run_smooth21_4s.sh) | 离线单条官方管线封装脚本（默认使用展示样例与女性 AR 参考） |
| [`work/scripts/fetch_weights.py`](work/scripts/fetch_weights.py) | 一键下载、SHA-256 校验并放置服务离线推理所需的 20 个权重/缓存文件（5 个 pretrained + 15 个 HF 缓存文件，共 2.43 GiB；默认 hf-mirror.com，支持断点续传与 `--check`） |
| `work/scripts/{monitor_resources.sh,download_remaining.sh,convert_hubert_bf16.py}` | 资源监控、补充权重下载、HuBERT bf16 转换脚本 |
| [`work/evidence/acceptance_20261216/`](work/evidence/acceptance_20261216/README.md) | 2026-12-16 验收证据（两次真实 CPU 推理 + 7 条错误路径 + 健康/预览资源） |
| [`work/evidence/delivery/`](work/evidence/delivery/README.md) | 2026-11-20/27 交付证据（AR 修复、API 行为、配置快照、离线复现、平台测试、成功任务，完整 68 项校验） |
| `work/evidence/formal30_20261121_cpu/` | 正式 30 条实验证据精选子集（见目录内 [README.md](work/evidence/formal30_20261121_cpu/README.md) 与 [PERSONAL_MODULE_REPORT.md](work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md)） |
| `work/evidence/{projection_math_check.json,source_sha256.txt,cpu_patches.diff,eval_smooth21_4s.json,author_demo_audio_stats.json}` | 投影数学检查、源码哈希、CPU 补丁差异等 |

## 2. 环境与安装

已有验证环境：Ubuntu 22.04.5 LTS（内核 5.15.0-186-generic），Python 3.10.12，Node.js v22.23.0；CPU 推理（无 CUDA）。正式实验与推理在本机（华为云 ECS，8 vCPU / 15.2 GiB，无 GPU）完成；早期交付调查（`work/evidence/delivery/environment.txt`）记录的是旧 2 vCPU / 3.8 GB 实例。

已验证的主要依赖版本：torch 2.4.0+cpu、torchaudio 2.4.0+cpu、transformers 4.46.3、huggingface_hub 0.36.2、numpy 1.26.4、scipy 1.13.1、soundfile 0.12.1、librosa 0.10.2、pyarrow 25.0.1、matplotlib 3.10.9、safetensors 0.8.0、speechbrain 1.0.3、funasr 1.1.5、modelscope 1.18.1、hydra-core 1.3.2、omegaconf 2.3.1、einops 0.8.0、pydub 0.25.1、pyloudnorm 0.1.1、imageio-ffmpeg 0.8.1；服务依赖 fastapi 0.115.6、uvicorn 0.34.0、python-multipart 0.0.20、requests 2.34.2；系统需 `ffmpeg`。

以下命令均以 **fork 仓库根目录** 为当前目录执行：

```bash
cd algorithms/a095
python3.10 -m venv .venv

# CPU 版 torch / torchaudio
.venv/bin/pip install torch==2.4.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cpu

# 官方仓库依赖 + 实验框架依赖 + 平台服务依赖
.venv/bin/pip install -r "voice-anon-simple/Projected CFG Anonymization/requirements.txt"
.venv/bin/pip install -r experiments/requirements.txt
.venv/bin/pip install -r platform/service/requirements.txt

# 下载、校验离线推理权重（20 个文件，约 2.43 GiB；默认 hf-mirror.com）
.venv/bin/python work/scripts/fetch_weights.py
```

`work/scripts/fetch_weights.py` 仅依赖 Python 标准库：按固定 commit 从 `https://hf-mirror.com` 下载（失败回退 `https://huggingface.co`），逐文件校验 SHA-256，支持断点续传并跳过已校验通过的文件；`--check` 只校验不下载，`--hf-cache` / `--pretrained-dir` 可覆盖目标目录。完成后再启动服务即可在 `HF_HUB_OFFLINE=1` 下离线运行。

CPU 适配已写入代码（HuBERT 默认 float32；BigVGAN 增加默认关闭的 `clamp_output` 诊断开关），差异见 [`work/evidence/delivery/reproduction/cpu_patches.diff`](work/evidence/delivery/reproduction/cpu_patches.diff)。

## 3. 权重、缓存与数据（不随仓库分发）

| 位置 | 内容 | 大小 | 获取方式 |
| --- | --- | --- | --- |
| `voice-anon-simple/Projected CFG Anonymization/pretrained/` | Seed-VC V2（`ar_base.pth`、`cfm_small.pth`）、ASTRAL（`bsq32`、`bsq2048`）、CAM++（5 个文件） | 896,571,214 B（约 856 MB） | `work/scripts/fetch_weights.py` 自动下载；也可在官方代码目录运行 `bash download_models.sh` 或历史脚本 `work/scripts/download_remaining.sh` 手动获取 |
| `~/.cache/huggingface/hub`（或 `HF_HOME`） | 服务推理所需缓存：`openai/whisper-small`（10 文件）、`nvidia/bigvgan_v2_22khz_80band_256x`（2 文件）、`facebook/hubert-large-ll60k`（3 文件，`pytorch_model.bin` 1,261,920,069 B） | 1,715,524,314 B（约 1.6 GiB） | `work/scripts/fetch_weights.py` 写入固定 commit 的 `models--org--repo/snapshots/<commit>/<file>` 与 `refs/main` 并创建 `version.txt`；`HF_HOME` 自定义时运行脚本需加 `--hf-cache` 保持一致（历史完整缓存另含 ASTRAL/CAM++ 等，共 3,243,021,985 B） |
| `work/experiments/models/whisper-small.en/` | Whisper WER 模型（仅离线实验需要，推理服务不需要） | 约 926 MB | `bash experiments/scripts/fetch_whisper_small_en.sh` |
| `work/experiments/models/ecapa-voxceleb/` | ECAPA 第二说话人模型（仅离线实验需要，推理服务不需要） | 约 86 MB | `bash experiments/scripts/fetch_ecapa_voxceleb.sh` |
| `work/experiments/data_formal/` | LibriSpeech dev-clean 30 条正式评测集与 10 条 AR 目标池 | — | `bash experiments/scripts/fetch_librispeech_dev_clean.sh` 后用 `prepare-data` 生成（见 `REPRODUCTION.md` §5） |
| `platform/service/assets/ar_reference_female_4s.wav` | 固定 4 秒女性 AR 参考（随仓库分发） | 128,044 B，SHA-256 `b319ef2013a5c62af880444a1485e65f23c6764ea7d09d8c2f347c31445c435b` | 已在仓库中 |

`work/scripts/fetch_weights.py` 覆盖前两行的全部 20 个离线推理文件，合计 2,612,095,528 B（约 2.43 GiB）；固定 commit 与逐文件 SHA-256 以脚本内常量为准（与下表及 `weights-inventory.txt` 一致）。若缓存中已有 `work/scripts/convert_hubert_bf16.py` 生成的 bf16 `model.safetensors`（630,926,216 B，SHA-256 `33d7c5c88da9b4252ff41d08c07f68ce489ba0b9ed4791a3890fcd3ce7cbb542`），脚本将其识别为 `pytorch_model.bin` 的等效权重并跳过下载，此时 20 项实际占用 1,981,101,675 B（约 1.85 GiB）。

主要权重 SHA-256（完整清单见 [`work/evidence/delivery/weights-inventory.txt`](work/evidence/delivery/weights-inventory.txt)）：

| 文件 | 字节 | SHA-256 |
| --- | --- | --- |
| `pretrained/seedvc_v2/v2/ar_base.pth` | 358,846,893 | `42e2afabf97e5d856580af1f81a9705423b4fb21bb9475cece9925b62355cc5c` |
| `pretrained/seedvc_v2/v2/cfm_small.pth` | 353,349,694 | `73ae18615dc8cb01710086629973198226dedc63ebeaab0aee17863d767b3474` |
| `pretrained/astral/bsq2048/bsq2048_light.pth` | 78,181,599 | `d7953115a60609c72a50bc79e88aa7248ffd4444b3912f89e8375ec1c6485fc6` |
| `pretrained/astral/bsq32/bsq32_light.pth` | 78,156,693 | `b01d6ba14a7af57ecc02b3eb5897a7e2abdaefab06b3f218d6709dc98b0e83a3` |
| `pretrained/campplus/campplus_cn_common.bin` | 28,036,335 | `3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8` |
| HF 缓存：HuBERT-large-ll60k（`model.safetensors`） | 630,926,216 | `33d7c5c88da9b4252ff41d08c07f68ce489ba0b9ed4791a3890fcd3ce7cbb542` |
| HF 缓存：HuBERT-large-ll60k（blob） | 1,261,920,069 | `45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0` |
| HF 缓存：BigVGAN v2 22 kHz（blob） | 449,228,171 | `e95ba25972d3de0628d99cd156e9315a9c018899bf739988959ebe3544080ced` |

官方仓库代码副本中 `inference_v2.py`、`modules/v2/vc_wrapper.py`、`modules/astral_quantization/default_model.py`、`modules/bigvgan/bigvgan.py` 含 CPU 适配改动，修改后与原始文件哈希见 [`work/evidence/delivery/reproduction/source_sha256.txt`](work/evidence/delivery/reproduction/source_sha256.txt)；`run.sh`、`modules/v2/cfm.py` 与原始一致。

## 4. 启动服务

```bash
# 在 fork 仓库根目录
cd algorithms/a095/platform/service
cp .env.example .env        # 按需修改 A095_ROOT / CORS / 限值；不提交 .env
./start.sh                  # 默认 127.0.0.1:8000，1 worker；需要 ../.venv 已按第 2 节建好
curl -s http://127.0.0.1:8000/healthz
```

- 首次启动前先在 `algorithms/a095` 运行 `.venv/bin/python work/scripts/fetch_weights.py` 准备 20 个权重/缓存文件（见第 3 节），之后可用 `--check` 随时复核。
- 服务启动时会检查官方代码、模型配置、AR 参考、`.venv` 与 CAM++ 脚本，缺失则拒绝启动；结果写入 `platform/data/`（已被 `.gitignore` 忽略，保留 24 小时后自动清理）。
- 接口：`GET /healthz`、`POST /process`（`multipart/form-data`：`audio` + `method_id=a095_voice_anonymization` + `parameters` JSON）、`GET /files/<job_id>/<file>`、`GET /api/jobs/<job_id>`；详见 [`platform/API.md`](platform/API.md)。
- 参数：`projection_preset`（`smooth21` 默认 / `smooth` / `global` / `token`）、`diffusion_steps`（默认 30）、`intelligibility_cfg_rate`、`similarity_cfg_rate`（留空用预设：smooth21 为 1.1 / 2.8）。
- 限制：输入 0.8–5.0 s、≤10 MB；输出上限 60 s；单 worker、1 个运行 + 1 个等待（再多返回 429）；任务超时 1200 s、请求等待 1500 s；4 秒输入在当前 8 vCPU 实例约 85–115 秒（旧 3.6 GB 实例约 5–6 分钟）。
- 平台前端接入位于 fork 仓库根目录：`public/methods/a095_voice_anonymization.json`（`adapter.endpoint` 默认 `http://127.0.0.1:8000/process`）与 `public/samples/a095_voice_anonymization/`（LibriSpeech CC BY 4.0 样例 `input.wav` 与真实推理 `output.wav`）。

真实请求示例（在 fork 仓库根目录执行，会同步等待 CPU 推理）：

```bash
curl -s -X POST http://127.0.0.1:8000/process \
  -F method_id=a095_voice_anonymization \
  -F 'parameters={"projection_preset":"smooth21","diffusion_steps":30}' \
  -F audio=@public/samples/a095_voice_anonymization/input.wav
```

端到端验证脚本：

```bash
cd algorithms/a095
.venv/bin/python platform/scripts/verify_e2e.py --health-only     # 仅健康检查
.venv/bin/python platform/scripts/verify_e2e.py \
  --audio ../../public/samples/a095_voice_anonymization/input.wav  # 真实推理（约 1–2 分钟）
```

## 5. 离线复跑与测试

单条官方管线（展示样例，女性 AR 参考）：

```bash
cd algorithms/a095
bash work/scripts/run_smooth21_4s.sh        # 自动定位归档根目录与默认样例；输出到 work/outputs/
```

正式 30 条实验（命令与输出位置见 [`REPRODUCTION.md`](REPRODUCTION.md) §5–§7，数据清单 sha256 `cad693ae…`）：

```bash
cd algorithms/a095/experiments
../.venv/bin/python -m unittest discover -s tests -v      # 24/24 通过
../.venv/bin/python -m a095_experiments.cli prepare-data --protocol formal30 --data-dir ../work/experiments/data_formal
# 再按 REPRODUCTION.md §7 运行 run / metrics / clip-study / report / analyze / audit-baseline
```

注意：`experiments/` 测试需在 `experiments/` 目录下运行；重跑请用新的 `--run-id`，不要覆盖封存的 `formal30_20261121_cpu`。

## 6. 证据与校验

```bash
cd algorithms/a095
sha256sum -c ARCHIVE_SHA256SUMS   # 362/362

(cd work/evidence/acceptance_20261216 && sha256sum -c checksums.sha256)   # 7/7
(cd work/evidence/delivery && sha256sum -c checksums.sha256)             # 68/68

# formal30_20261121_cpu 为精选子集：仅对已收录文件核对原始封存清单
cd work/evidence/formal30_20261121_cpu
while read -r h p; do f="${p#./}"; [ -f "$f" ] && printf '%s  %s\n' "$h" "$p" | sha256sum -c - || true; done < checksums.sha256 | grep -c ': OK'   # 90
```

- 验收（2026-12-16）：两次真实 CPU 推理（job `67935338a474` CAM++ 0.242729；job `0d50cd3bcd8a` CAM++ 0.342597）与 7 条错误路径全部符合预期 → [`work/evidence/acceptance_20261216/README.md`](work/evidence/acceptance_20261216/README.md)
- 交付证据（2026-11-20/27）：AR 资产修复（job `f998d8bf7543` CAM++ 0.324211）、API 行为（400/413/415/422/404/429/504/断开取消）、配置快照、离线复现（CAM++ 0.275995）、平台测试 6/6 → [`work/evidence/delivery/README.md`](work/evidence/delivery/README.md)
- 正式实验（2026-11-21，CPU）：30 条 LibriSpeech dev-clean（15 男/15 女、30 说话人、6.77–7.26 s）× 9 方法，270/270 成功、20/20 完整性 PASS、12/12 基线因果审计 PASS → [`work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md`](work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md)

### 核心结果（formal30_20261121_cpu，队友/本组 CPU 正式实验，未在当前实例复跑）

| 项 | 数字 |
| --- | --- |
| Smooth-21 vs Seed-VC Baseline：CAM++ | −0.044，95% CI [−0.069, −0.019]，p=0.001，dz=−0.661 |
| 同一对比：ECAPA | +0.004，CI [−0.018, +0.025]（跨 0，与 CAM++ 方向不一致） |
| 同一对比：逐句 WER / 语料 WER | +0.021 [−0.004, +0.046] / +0.017 [0.000, +0.037] |
| CAM++ 与 ECAPA 逐句相关 | 约 0.10；7 个非基线方法相对基线方向全部不一致 |
| Global / Token vs Baseline：ΔCAM++ | −0.057 [−0.083, −0.031] / −0.004 [−0.022, +0.015] |
| 2×2 消融（固定 scale2=3.0） | RT 主效应不显著；投影项主效应使 CAM++ 升高（No-RT +0.015、RT +0.011，p<0.01） |
| 削波 | 240/240 推理输出 clamp 前峰值 >1（均值 1.713，范围 1.613–1.871）；PCM16 削波 6.19–8.47%（基线 0.15%）；7 种幅值控制降到 0% 且 WER 不变，但 CAM++ 升 +0.011 至 +0.022 |

结论是混合的：**CAM++ 代理上有小幅显著改善，ECAPA 不复现，WER 点估计略差，投影项与随机目标未表现预期增益**；不能宣称“稳健的隐私提升”。图为 `work/evidence/formal30_20261121_cpu/analysis/figures/`、`clip_study/figures/` 与 `report/figures/` 下的全部 PNG（如 `method_ci.png`、`paired_deltas_vs_seedvc.png`、`model_agreement.png`、`clip_controls.png`、`ablation_2x2.png`、`clipping_diagnosis.png`），汇总见 [`PERSONAL_MODULE_REPORT.md`](work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md)。

### 展示样例（2026-12-22，当前 8 vCPU 实例真实推理）

- 输入：LibriSpeech dev-clean utterance `2277-149896-0034`（speaker 2277，女声，4.005 s，16 kHz PCM_16，128,204 B，SHA-256 `8c89d56631d5460963f47dbf22045e9366611a7eb17e1f837d1f0d6c661ff13f`），源 FLAC 71,183 B（SHA-256 `aa063190…`），来自分片 `librispeech-validation-clean.parquet`（SHA-256 `c816e936…`），CC BY 4.0。
- 推理：Smooth-21 / 30 步，job `9d02acef0b67`，推理 109.9 s、指标 3.51 s、总耗时 113.41 s；输出 22.05 kHz 单声道 7.129 s、314,412 B、SHA-256 `e7065b8d3e833d09782a5fe5d691fd0836d9cc24c8a066e6deb97880c9fd844d`；CAM++ 源-输出余弦 0.129394；输出 RMS −8.82 dBFS、峰值 0 dBFS、削波比例 0.047518。文件与溯源见 fork 仓库根目录 `public/samples/a095_voice_anonymization/`。

## 7. 许可证与署名

- 官方代码 `xs125-stack/voice_anon_simple` 为 GPL-3.0，许可证与声明见 [`voice-anon-simple/LICENSE.txt`](voice-anon-simple/LICENSE.txt)、[`voice-anon-simple/NOTICE`](voice-anon-simple/NOTICE) 与 [`voice-anon-simple/Projected CFG Anonymization/LICENSE`](voice-anon-simple/Projected CFG Anonymization/LICENSE)；方法基于 Seed-VC（<https://github.com/Plachtaa/seed-vc>）。
- 本归档仅用于课程研究展示；预训练权重归原作者发布方所有，不随仓库分发。上传或处理语音前需确认拥有授权。
- 展示样例来自 LibriSpeech（OpenSLR SLR12，CC BY 4.0；Panayotov et al., ICASSP 2015）。

## 8. 已知限制

- 正式实验为单一 seed（1234）、30 条样本、30 名说话人；AR 与扩散采样未固定随机种子，输出不逐字节复现（同输入多次运行时长与相似度不同）。
- CAM++/ECAPA 余弦只是客观说话人相似度代理，不是 ASV EER 或主观匿名性；Whisper WER 不是主观可懂度，未做人类听测。
- 削波控制仅覆盖 6 条样本 × 2 方法 × 7 种控制，结论不外推到全部数据。
- 浏览器端人工点击/试听验收尚未完成（服务器无图形浏览器，记录见 [`BROWSER_ACCEPTANCE.md`](BROWSER_ACCEPTANCE.md)）。
- 本归档不含权重、HF 缓存、原始/raw 音频与波形/频谱大图；`work/evidence/` 中封存的历史文档/JSON 保留原主机路径与当时数值。
