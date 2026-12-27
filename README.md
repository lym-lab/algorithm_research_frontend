# 第 A001-009-090 组：面向零样本语音克隆的主动隐私保护与多语匿名化复现及增强

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A001-009-090 组 |
| 选题名称 | 面向零样本语音克隆的主动隐私保护与多语匿名化复现及增强 |
| 成员 | 王万淇（1120243224，`Quin557`）：三篇论文核心适配与基线复现、L2/L3 跨信道与机理分析、Web 服务与华为云部署；刘澜轩（1120241269，`nothing-4413`）：多语与全量评测验证、L1/L4 改进实验（Enkidu-Plus / CS-Guard-Anon）、样例整理与文档核验 |
| 方法 ID | `group_a001_009_090_e2e_vguard`、`group_a001_009_090_enkidu_plus`、`group_a001_009_090_cs_guard_anon` |
| 本组仓库与提交分支 | Fork 提交分支：`https://github.com/nothing-4413/algorithm_research_frontend/tree/group_a001_009_090_submission`（完整前后端与算法代码均自包含于本仓库 [`algorithms/group_a001_009_090_voice_privacy/`](algorithms/group_a001_009_090_voice_privacy/)，克隆本 Fork 即可直接运行） |

本项目针对零样本语音克隆与声纹窃取风险，在统一框架下完整复现并横向对比了三条正交技术路线的顶会方案：波形级逐条对抗微扰（**A001 · E2E-VGuard**，NeurIPS 2025）、实时频域通用补丁（**A009 · Enkidu**，ACM MM 2025）以及级联多语重合成匿名化（**A090 · Code-Switching Voice Anonymization**，Interspeech 2025）。在此基础上，系统评测了三类方法在 12 种真实社交压缩与降噪信道下的脆弱性差异，并针对实测失效提出了两项改进方法：**Enkidu-Plus**（频带掩码 + 静音能量门控 + 可微 EoT）与 **CS-Guard-Anon**（零重训双语防意译解码引导），全套算法源码、HTTP 服务与评测结果均内置于本 Fork 仓库中，可直接一键启动并联调本平台前端。

## 2. 论文与代码来源

- **论文与官方代码来源**（上游 `third_party/` 代码零修改，通过独立插件适配层调用）：
  1. **A001 · E2E-VGuard**：*E2E-VGuard: End-to-End Proactive Defense Against Zero-Shot Voice Cloning*（NeurIPS 2025，[arXiv:2511.07099](https://arxiv.org/abs/2511.07099)）。官方代码基线：`https://github.com/wxzyd123/E2E-VGuard`（锁定提交 `f303c1d`）。
  2. **A009 · Enkidu**：*Enkidu: Real-Time Proactive Voice Privacy Protection Against Deepfake Cloning*（ACM MM 2025，[arXiv:2507.12932](https://arxiv.org/abs/2507.12932)）。官方代码基线：`https://github.com/NoobCodeNameless/Enkidu`（锁定提交 `93c388e`）。
  3. **A090 · Code-Switching Voice Anonymization (GANmulti)**：S. Meyer et al., *Code-Switching Voice Anonymization*（Interspeech 2025）。官方代码基线：`https://github.com/DigitalPhonetics/speaker-anonymization`（`codeswitching` 分支锁定提交 `0e688e4`，含子模块 `IMSToucan@dab8fe99`）。
- **本组算法代码位置**：全部自包含于本 Fork 分支 [`algorithms/group_a001_009_090_voice_privacy/`](algorithms/group_a001_009_090_voice_privacy/)，克隆本 Fork 即可直接运行，不依赖任何额外私有或外部开发仓库。
- **离线模型权重归档（12.33 GB，含 `SHA256SUMS.txt` 与 `RESTORE_GUIDE.txt`）**：百度网盘 [https://pan.baidu.com/s/1l4YpAV_wWt9jYa3A6X6WFQ?pwd=xsnq](https://pan.baidu.com/s/1l4YpAV_wWt9jYa3A6X6WFQ?pwd=xsnq)（提取码 `xsnq`）。
- **第三方许可证与引用说明**：各上游项目分别遵循其仓库自带开源许可证（MIT / Apache-2.0），所依赖公开语料（LibriTTS、LibriSpeech、VCTK、CMU ARCTIC、THCHS-30、AISHELL-1、Common Voice fr-FR、Bangor MIAMI、CS-Dialogue）仅用于课程学术复现与评测。

## 3. 本组实现内容

在零修改上游官方源码的前提下，本组在 [`algorithms/group_a001_009_090_voice_privacy/`](algorithms/group_a001_009_090_voice_privacy/) 中完成了统一核心框架（`src/core/`）、三篇插件适配（`src/plugins/{a001,a009,a090}/`）、平台兼容 HTTP 服务（`app/backend/main.py` + `start_backend.py`）与两项面向真实信道的原创改进。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| A001 E2E-VGuard 复现（LibriTTS 243 说话人全覆盖、`n=973`、11 信道矩阵、Table 4 消融、GPT-SoVITS v2 克隆实测） | 已完成 | `algorithms/group_a001_009_090_voice_privacy/src/plugins/a001/`；冻结结果见 `results/baseline/a001_v2.json` 与 `papers/a001/repro.md` |
| A009 Enkidu 复现（6 TTS × 5 ASV 异构克隆评测、英/中/法三语评测、中文 RMS 等响度恢复） | 已完成 | `algorithms/group_a001_009_090_voice_privacy/src/plugins/a009/`；冻结结果见 `results/baseline/a009.json` 与 `papers/a009/repro.md` |
| A090 GANmulti 全量复现（Libri/VCTK/MIAMI/CS-Dialogue 四大基准共 29,735 条 + GANmono 消融） | 已完成 | `algorithms/group_a001_009_090_voice_privacy/src/plugins/a090/`；15 份官方 `results.txt` 见 `results/repro_final/a090_full/` 与 `papers/a090/repro.md` |
| 原创改进 1：Enkidu-Plus（300–3600 Hz 共振峰掩码 + 静音包络门控 + 可微 EoT） | 已完成 | `algorithms/group_a001_009_090_voice_privacy/src/plugins/a009/`；静音泄露 -21.57 dB，谱减降噪能量存活率 47.7% -> 99.9%，见 `results/bonus/l4_enkidu_plus_ablation.json` |
| 原创改进 2：CS-Guard-Anon（零重训中英混说双语防意译引导） | 已完成 | `algorithms/group_a001_009_090_voice_privacy/src/plugins/a090/engine.py`；中英切换清零率由 8.0% 降至 4.0%（-50%），见 `results/bonus/l4_a090_cs_guard.json` |
| 课程平台 HTTP 契约适配、单进程四模型隔离与一键启动入口 | 已完成 | `algorithms/group_a001_009_090_voice_privacy/app/backend/main.py`、`start_backend.py`、`run_all.py`、`tests/test_web_api.py` |
| 3 个方法配置文件、目录索引、标准化 WAV 样例与前端契约单测 | 已完成 | `public/methods/group_a001_009_090_*.json`、`public/methods/index.json`、`public/samples/group_a001_009_090_*/`、`tests/group_a001_009_090_manifest.test.js` |

## 4. 输入、输出与参数

三个方法统一由 `POST /api/process`（`multipart/form-data`）受理请求，单文件大小上限 25 MB，服务端自动重采样至各模型原生采样率（A001 为 24 kHz，A009 / A090 为 16 kHz）。

### 输入字段（三方法共用）

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_audio` | 音频（`audio/wav`、`audio/mpeg`、`audio/flac` 等浏览器支持格式） | 是 | 单文件 <= 25 MB；单声道/双声道均可，服务端自动解码并转单声道 |

### 参数字段

| 所属方法 | 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- | --- |
| `group_a001_009_090_e2e_vguard` | `epochs` | `integer` | 默认 `30`，范围 `10`–`500`（步长 `10`） | sign-PGD 迭代步数；交互体验建议 `10`–`50`，论文全量口径为 `500` |
| `group_a001_009_090_e2e_vguard` | `timbre_mode` | `select` | 默认 `untargeted`（可选 `untargeted` / `targeted`） | 音色对抗优化方向 |
| `group_a001_009_090_e2e_vguard` | `run_asr` | `boolean` | 默认 `true` | 是否在指标报告中附带保护前后目标 ASR 转写与 WER |
| `group_a001_009_090_enkidu_plus` | `noise_level` | `number` | 默认 `0.4`，范围 `0.05`–`0.8`（步长 `0.05`） | 频域补丁扰动强度系数 η（低响度中文语料建议 `0.06`–`0.15`） |
| `group_a001_009_090_enkidu_plus` | `attack` | `select` | 默认 `none`（可选 `none` / `opus_16` / `opus_8` / `resample_8k` / `sg_denoise`） | 对保护后音频额外施加真实信道压测并复核 ECAPA 声纹拦截状态 |
| `group_a001_009_090_cs_guard_anon` | `cs_enhance` | `boolean` | 默认 `true` | 是否启用 CS-Guard-Anon 双语防意译引导 |
| `group_a001_009_090_cs_guard_anon` | `run_asr` | `boolean` | 默认 `false` | 是否对重合成输出执行二次 Whisper 转写复核 |

### 输出文件

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 隐私保护音频 (Protected) | WAV | 经所选方法保护或匿名重合成后的 16-bit PCM 音频，可在页面直接试听与下载 |
| 信道测试后音频（仅 `attack != none` 时返回） | WAV | 施加 Opus / 8 kHz 重采样 / 谱门限降噪后的音频，用于对比抗失真效果 |
| 原始输入音频 (Original) | WAV | 统一转码后的原始输入参考音，方便 A/B 对比 |
| 评测指标报告 (Metrics JSON) | JSON | 包含 ECAPA 声纹余弦相似度（标定拒识阈值 `0.3706`）、SNR、PESQ、STOI、运行耗时、ASR 转写与信道复核结果 |

## 5. 环境与安装

- **已验证环境**：
  - 服务端：Ubuntu 22.04 x86_64（华为云 ECS `x1.8u.32g`，8 vCPU / 32 GiB RAM，CPU 实测 4 模型热加载峰值内存 `7.8 GiB`）及 Windows 11 + CUDA 12.1（NVIDIA GeForce RTX 4070 Laptop GPU / RTX 4090）。
  - 基础运行时：`Git`、`Python 3.10`、`Node.js >= 22`（已验证 `24.20.0`）。
    - **Windows 快捷安装前置工具**：`winget install Python.Python.3.10 OpenJS.NodeJS.LTS Git.Git`（依赖中的 `imageio-ffmpeg` 与 `espeakng-loader` 会自动内置所需运行时，无需手动管理员安装 `espeak-ng`）。
    - **Ubuntu / Debian 快捷安装前置工具**：`sudo apt update && sudo apt install -y git python3.10 python3.10-venv ffmpeg libsndfile1 espeak-ng`（并确保 `node -v >= 22`）。
  - 核心 Python 依赖：`torch 2.3.0`、`torchaudio 2.3.0`、`transformers 4.44.2`、`speechbrain 1.0.0`、`openai-whisper 20231117`、`fastapi`、`uvicorn`、`pystoi`、`torch-pesq`、`espeakng-loader`（Windows）。
- **依赖文件位置**：[`algorithms/group_a001_009_090_voice_privacy/requirements.txt`](algorithms/group_a001_009_090_voice_privacy/requirements.txt) 及 [`algorithms/group_a001_009_090_voice_privacy/requirements/`](algorithms/group_a001_009_090_voice_privacy/requirements/)。
- **权重放置位置（唯一需手动下载的外部资源）**：从第 2 节百度网盘下载 12.33 GB 离线权重包（提取码 `xsnq`），按包内 `RESTORE_GUIDE.txt` 解压合并至 `algorithms/group_a001_009_090_voice_privacy/` 目录（生成 `checkpoints/` 与 `third_party/` 下对应权重子目录），并可按 `SHA256SUMS.txt` 或 `tools/check_weights.py` 校验完整性。

### 方式 A（推荐）：一键初始化并运行完整项目（Windows / Linux / macOS 通用）

本仓库内置跨平台一键引导与启动脚本 [`algorithms/group_a001_009_090_voice_privacy/run_all.py`](algorithms/group_a001_009_090_voice_privacy/run_all.py)（仅使用标准库，可用任意系统 `python` 直接运行）。脚本会自动定位本机 Python 3.10、拉取三篇官方上游代码并建立 `checkpoints` 链接、创建 `.venv` 并安装全部前后端依赖、自动修正 StyleTTS2 相对路径，并同时启动后端（`8000`）与前端（`5173`）：

```bash
# 1. 克隆本组 Fork 分支并进入仓库根目录
git clone -b group_a001_009_090_submission https://github.com/nothing-4413/algorithm_research_frontend.git
cd algorithm_research_frontend

# 2. 一键拉取三篇官方上游源码并安装全部前后端依赖（自动检测 NVIDIA GPU / CPU；国内网络推荐加 --mirror）
python algorithms/group_a001_009_090_voice_privacy/run_all.py --setup-only --mirror

# 3. （手动步骤）将百度网盘离线权重包（提取码 xsnq）解压合并至 algorithms/group_a001_009_090_voice_privacy/
#    （注：若已先解压权重再运行 run_all.py，setup_third_party.py 也会自动保留已有权重并合并上游源码）

# 4. 一键同时启动后端（8000）与前端（5173）（自动校验并修正 StyleTTS2 相对配置路径）
python algorithms/group_a001_009_090_voice_privacy/run_all.py
```

常用一键参数：
- **环境就绪自检（不改动文件）**：`python algorithms/group_a001_009_090_voice_privacy/run_all.py --check-only`
- **仅安装环境不启动服务**：`python algorithms/group_a001_009_090_voice_privacy/run_all.py --setup-only --mirror`
- **强制指定设备**：`--device cpu` 或 `--device cuda`（默认 `--device auto` 自动识别）
- **显式指定 Python 3.10 路径**：`--python C:\path\to\python310\python.exe`（或设置环境变量 `E2E_PYTHON`）
- **仅预览前端与 5 组预置样例（无需 Python 3.10 或离线权重）**：`python algorithms/group_a001_009_090_voice_privacy/run_all.py --frontend-only`

### 方式 B（备选）：手动分步安装命令

如需自定义虚拟环境或在受限网络下逐项排查，可按顺序执行：

```bash
# 1. 克隆本组 Fork 分支
git clone -b group_a001_009_090_submission https://github.com/nothing-4413/algorithm_research_frontend.git
cd algorithm_research_frontend

# 2. 拉取三篇论文官方上游基线代码到 third_party/，并自动创建 third_party/E2E-VGuard/checkpoints 链接
python algorithms/group_a001_009_090_voice_privacy/setup_third_party.py

# 3. 创建 Python 3.10 虚拟环境并激活
cd algorithms/group_a001_009_090_voice_privacy
python3.10 -m venv .venv                           # Windows PowerShell: py -3.10 -m venv .venv
source .venv/bin/activate                          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3a. 先装 PyTorch 2.3.0（按需二选一：CPU 或 CUDA 12.1）
pip install -r requirements/torch_cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
# 若有 NVIDIA GPU（CUDA 12.1），改为：
# pip install -r requirements/torch_cu121.txt --extra-index-url https://download.pytorch.org/whl/cu121

# 3b. 安装核心依赖、Whisper（关闭构建隔离避免新版 setuptools 缺 pkg_resources）并锁回兼容版本
pip install setuptools==75.6.0
pip install -r requirements.txt
pip install --no-build-isolation openai-whisper==20231117
pip install --force-reinstall --no-deps numpy==1.23.5 huggingface_hub==0.25.2 transformers==4.44.2

# 4. 还原百度网盘离线权重（解压至本目录 checkpoints/ 与 third_party/）后修正 StyleTTS2 相对配置路径并自检
python tools/patch_styletts2_config.py
python tools/check_env.py
python tools/check_weights.py
```

## 6. 启动与运行

算法配置文件位置：
- [public/methods/group_a001_009_090_e2e_vguard.json](public/methods/group_a001_009_090_e2e_vguard.json)
- [public/methods/group_a001_009_090_enkidu_plus.json](public/methods/group_a001_009_090_enkidu_plus.json)
- [public/methods/group_a001_009_090_cs_guard_anon.json](public/methods/group_a001_009_090_cs_guard_anon.json)

### 1. 一键同时启动前后端（推荐）

在仓库根目录直接运行（首次自动补全依赖，后续启动自动跳过已安装步骤）：

```bash
python algorithms/group_a001_009_090_voice_privacy/run_all.py
```

启动完成后终端会输出访问地址：
- 前端页面：`http://127.0.0.1:5173`
- 后端健康检查：`http://127.0.0.1:8000/health`（预期返回 `{"status": "ok", ...}`）
- 平台算法接口：`http://127.0.0.1:8000/api/process`
- 按 `Ctrl+C` 可同时优雅停止前后端进程。

### 2. 分开手动启动后端与前端（或云主机部署）

如需分开在两个终端启动，或部署到远程云主机（如华为云 ECS）：

1. **启动内置后端算法服务（默认监听 `127.0.0.1:8000`）**：使用已安装依赖的 `.venv` 解释器运行：
   ```bash
   # Linux / macOS
   algorithms/group_a001_009_090_voice_privacy/.venv/bin/python algorithms/group_a001_009_090_voice_privacy/start_backend.py --device cpu --port 8000

   # Windows PowerShell（有 NVIDIA GPU 时可将 --device cpu 改为 --device cuda）
   .\algorithms\group_a001_009_090_voice_privacy\.venv\Scripts\python.exe algorithms\group_a001_009_090_voice_privacy\start_backend.py --device auto --port 8000
   ```
   如部署在远程云主机，加参数 `--host 0.0.0.0` 并将上述三个方法 JSON 中的 `adapter.endpoint` 改为 `http://<云主机公网IP>:8000/api/process` 即可。

2. **启动课程前端并找到本组方法**：另开一个终端，在仓库根目录执行：
   ```bash
   npm install
   npm run dev
   ```

打开前端地址后，在“方法集合”中筛选“主动防御”或搜索 `A001` / `Enkidu` / `CS-Guard`，即可看到本组 3 个方法卡片（路由 `#/methods/group_a001_009_090_e2e_vguard`、`#/methods/group_a001_009_090_enkidu_plus`、`#/methods/group_a001_009_090_cs_guard_anon`）。

### 3. 完成第一次处理

推荐先进入 **`group_a001_009_090_enkidu_plus`**，上传 [public/samples/group_a001_009_090_enkidu_plus/input.wav](public/samples/group_a001_009_090_enkidu_plus/input.wav)（或直接点击“用样例试一试”），保持 `noise_level = 0.4`、选择 `attack = sg_denoise`，点击“开始处理”，约数毫秒至 1 秒内即返回保护后音频、降噪攻击后音频与指标报告 JSON。

### 4. 结果位置、下载与清理

前端处理完成后可直接在页面播放器试听并点击下载各产物（WAV 与 JSON）。后端临时运行文件生成于 `algorithms/group_a001_009_090_voice_privacy/results/web/`，清理时删除该目录下生成的临时文件即可。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 复现参数 | 观察重点与实测指标 |
| --- | --- | --- | --- | --- |
| A001 · LibriTTS 5339 反克隆保护 | [input.wav](public/samples/group_a001_009_090_e2e_vguard/input.wav) | [output.wav](public/samples/group_a001_009_090_e2e_vguard/output.wav) | `epochs=500, timbre_mode=untargeted, run_asr=true` | 保留原音色（SNR 17.41 dB，STOI 0.910），目标 ASR WER 97.5%，GSV v2 克隆相似度下降 58.5% |
| A009 · LibriSpeech 4446 实时保护 | [input.wav](public/samples/group_a001_009_090_enkidu_plus/input.wav) | [output.wav](public/samples/group_a001_009_090_enkidu_plus/output.wav) | `noise_level=0.4, attack=none` | 静音段干净（泄露 -21.57 dB），CPU 耗时 ~5 ms，ECAPA SECS 0.1635（< 0.3706 拒识） |
| A009 · 谱门限降噪抗压复核 | [input.wav](public/samples/group_a001_009_090_enkidu_plus/input.wav) | [output_sg_denoise.wav](public/samples/group_a001_009_090_enkidu_plus/output_sg_denoise.wav) | `noise_level=0.4, attack=sg_denoise` | 经克隆前去噪攻击后 ECAPA SECS 0.1476（保护持续存活）；原版同条件下跳涨 +0.282 |
| A090 · Bangor MIAMI 西英混说匿名 | [input.wav](public/samples/group_a001_009_090_cs_guard_anon/input.wav) | [output.wav](public/samples/group_a001_009_090_cs_guard_anon/output.wav) | `cs_enhance=true, run_asr=false` | 整段重合成彻底替换音色（ECAPA SECS < 0.05），双语语义保持可懂 |
| A090 · CS-Dialogue 中英混说防吞词 | [input_zh_en.wav](public/samples/group_a001_009_090_cs_guard_anon/input_zh_en.wav) | [output_zh_en_cs_guard.wav](public/samples/group_a001_009_090_cs_guard_anon/output_zh_en_cs_guard.wav) | `cs_enhance=true, run_asr=false` | 保持 100% ASV 拒识的同时将句内英文切换点（CSP）由标准流程的 5 恢复至 15（3 倍） |

## 8. 验证与已知限制

- **已执行测试与结果**：
  - 前端契约与本组清单校验：`npm test` 全量通过（含内置 6 项契约测试及 `tests/group_a001_009_090_manifest.test.js` 2 项本组专项校验）；`npm run build` 0 报错。
  - 后端与算法单测：`pytest -q algorithms/group_a001_009_090_voice_privacy/tests` 在离线权重就位时通过 `53 passed, 2 deselected`（未放置离线权重时 `test_gsv_backend_paths` 会自动 skip，其余非权重用例全部通过）。
  - 课程官方前端全链路实测：已通过本 Fork 预览前端直连本地后端（`127.0.0.1:8000/api/process`）逐一跑通 `a009_plus + sg_denoise`（`964.6 ms`，ECAPA `0.1633 -> 0.1474`）、`a090`（ECAPA `0.1467` 拒识）与 `a001`（30 steps，`SNR 14.37 dB`、`STOI 0.9248`）。
  - 云端全栈实测：2026-12-21 在华为云 ECS（`x1.8u.32g`，8 vCPU / 32 GiB，Ubuntu 22.04，纯 CPU 离线权重模式）完成四模型同进程热加载实测，内存占用 `7.8 GiB / 30 GiB`。
- **接口可用性与访问条件**：
  - 按需计费华为云演示实例已于答辩结束后停机释放，当前方法 JSON 默认指向本 Fork 内置后端地址 `http://127.0.0.1:8000/api/process`；按第 5–6 节一键启动后即可本地或云端实时调用，未启动后端时仍可在前端直接试听第 7 节全部 5 组输入输出样例。
- **已知限制与耗时说明**：
  - `a001` 为逐条波形 PGD 反传优化，纯 CPU 运行 500 步需数分钟，同步 HTTP 交互建议保持 10–50 步或在 GPU 环境运行；`a090` 长音频（>30 s）在纯 CPU 下需 40–50 s。
  - `a009` 单说话人通用补丁跨未见说话人零样本泛化存在衰减，实际部署需按目标说话人执行一次约 35 s（GPU）离线补丁拟合。
  - 前端点击“取消”会中止当前 `fetch` 请求（`AbortController`）；后端持有单进程模型推理锁（`MODEL_LOCK`），并发重算力请求按队列顺序执行以防 OOM。

## 9. 附加文档

- [本组算法与后端模块说明](algorithms/group_a001_009_090_voice_privacy/README.md)
- [三篇论文汇总结果（RESULTS.md）](algorithms/group_a001_009_090_voice_privacy/RESULTS.md)
- [HTTP 接口说明（docs/api.md）](algorithms/group_a001_009_090_voice_privacy/docs/api.md)
- [数据集与评测清单说明（docs/datasets.md）](algorithms/group_a001_009_090_voice_privacy/docs/datasets.md)
- [华为云与本地部署指南（docs/deploy.md）](algorithms/group_a001_009_090_voice_privacy/docs/deploy.md)
- [跨信道脆弱性与双路改进实验说明（docs/bonus/README.md）](algorithms/group_a001_009_090_voice_privacy/docs/bonus/README.md)
- [A001 复现记录](algorithms/group_a001_009_090_voice_privacy/papers/a001/repro.md) ｜ [A009 复现记录](algorithms/group_a001_009_090_voice_privacy/papers/a009/repro.md) ｜ [A090 复现记录](algorithms/group_a001_009_090_voice_privacy/papers/a090/repro.md)
- [平台原始使用说明](docs/使用说明.md) ｜ [算法接入规范](docs/算法接入规范.md)
