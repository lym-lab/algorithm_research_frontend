# 第T003组：SyncBreaker 音频驱动说话人像主动多模态保护

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 T003 组 |
| 选题名称 | SyncBreaker 音频驱动说话人像主动多模态保护 |
| 成员 | 潘治鑫（`@panzhixin0650-droid`，核心算法复现、代码实现、三项拓展实验与结果分析）；蔺钶童（无公开 GitHub 账号，负责华为云部署、前端交互适配、项目报告与展示材料） |
| 方法 ID | `group_t003_syncbreaker` |
| 本组仓库与提交分支 | [panzhixin0650-droid/algorithm_research_frontend](https://github.com/panzhixin0650-droid/algorithm_research_frontend) / 分支 [`group_t003_submission`](https://github.com/panzhixin0650-droid/algorithm_research_frontend/tree/group_t003_submission) |

本方法针对音频驱动说话人像生成模型（如公开版 Hallo）带来的恶意伪造风险，在人像照片与驱动语音发布前分别注入人眼和人耳难以察觉的微扰，实现主动防御。输入一张 512×512 正面人像照片与一段不少于 3.2 秒的 16 kHz 语音，输出受保护人像、受保护语音，并可驱动 Hallo 生成 80 帧未保护与保护后对照视频及 Sync / PESQ / SSIM 指标报告，目标是在保证原始素材画质与听感的同时，显著压低伪造视频的口型同步得分并破坏伪造画面连贯性。

## 2. 论文与代码来源

- **目标论文**：Zhang et al., *SyncBreaker: Stage-Aware Multimodal Adversarial Attacks on Audio-Driven Talking Head Generation*, 2026，[arXiv:2604.08405v3](https://arxiv.org/abs/2604.08405)（原论文仓库未公开实现代码）。
- **依赖的开源代理模型与评测基线**：
  - [fudan-generative-vision/hallo](https://github.com/fudan-generative-vision/hallo)（commit `8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2`，MIT License）：音频驱动说话人像扩散代理模型；
  - [joonson/syncnet_python](https://github.com/joonson/syncnet_python)：SyncNet v2 口型同步评测；
  - `face-alignment` / S3FD、`pesq`、`Wav2Vec 2.0`、`Kim_Vocal_2`（ONNX）等公开评测与声学组件。
- **本组独立源码仓库与版本**：[panzhixin0650-droid/SyncBreaker](https://github.com/panzhixin0650-droid/SyncBreaker/tree/3387dc5)（固定提交 `3387dc5`），包含完整五轮算法源码、华为云三阶段推理服务与一键安装脚本。
- **平台接入适配代码**：本仓库 [`algorithms/group_t003_syncbreaker/adapter_server.py`](algorithms/group_t003_syncbreaker/adapter_server.py)。
- **许可证与引用说明**：第三方模型权重及上游源码沿用各自原始开源协议（Hallo 为 MIT License，具体见主仓库 `vendor/` 目录及各模型仓库声明）；本项目仅用于学术复现与主动防御教学演示。

## 3. 本组实现内容

在论文全闭源的条件下，本组从零实现并迭代了五轮多模态主动保护方案，完成面向课程统一前端的 HTTP 适配接入：

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 图像流 MIS 复现与双隐蔽问题修复（Hallo 边缘人脸遮罩负索引越界、参考帧分支错位）+ 幂次动量高斯 Polyak 投影 | 已完成 | 主仓库 `syncbreaker/mis_aligned.py`；HDTF + CelebA-HQ 共 100 对样本实测 |
| 语音流 CAF 复现与改进（值投影时序方差 + 可微 `Kim_Vocal_2` 穿透 + 原声引导人像解耦） | 已完成 | 主仓库 `syncbreaker/audio_guard.py`、`syncbreaker/balance_guard.py`、`syncbreaker/wave_front.py`；16/16 主表指标优于原论文 |
| 拓展研究一：抗 8 kHz 窄带重采样双路径 EOT 加固 | 已完成 | 主仓库 `syncbreaker/dual_path_8khz.py`；100 对重采样后均 Sync 从 3.870 压至 1.269（降幅 67.2%，97/100 胜出） |
| 拓展研究二：抗 ≤20 ms 随机剪辑的动态 8 点相移优化 | 已完成 | 主仓库 `syncbreaker/phase_guard.py`；100 对未知偏移 Sync 降至 2.553（CelebA，原 4.213）/ 2.242（HDTF，原 3.980），96/100 胜出固定 8 点 |
| 拓展研究三：基于 STFT 频谱掩蔽的 34 dB 高音质语音保护 | 已完成 | 主仓库 `syncbreaker/spectral_guard.py`；100/100 对 PESQ 全面提升（均值 +0.436，CelebA 3.412→3.841，HDTF 3.317→3.760） |
| 华为云 ModelArts（V100 32GB）与 AutoDL 一键部署及三阶段进程级显存清理流水线 | 已完成 | 主仓库 `scripts/setup_cloud.sh`、`service/inference.py`、`service/worker.py`；实测峰值显存 18.74 GB |
| 统一平台方法配置、静态样例与同步 HTTP 适配服务 | 已完成 | [`public/methods/group_t003_syncbreaker.json`](public/methods/group_t003_syncbreaker.json)、[`algorithms/group_t003_syncbreaker/adapter_server.py`](algorithms/group_t003_syncbreaker/adapter_server.py)；通过 `npm test`、`npm run build` 及接口自测 |

## 4. 输入、输出与参数

### 输入字段

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `portrait` | 图像（PNG / JPEG / WEBP） | 是 | 单张清晰正面人像，文件不超过 20 MB，最长边不超过 8192 px，处理时自动居中缩放至 512×512 |
| `audio` | 音频（WAV / MP3 / M4A / FLAC / OGG） | 是 | 含清晰人声，时长不少于 3.2 秒，文件不超过 30 MB，处理时自动转码为 16 kHz 单声道并截取前 3.2 秒（80 帧） |

### 额外参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | `select` | 默认 `joint`；可选 `joint`（双流联合）、`caf`（仅语音保护） | 切换双模态联合防护或零人像扰动的纯语音防护 |
| `strength` | `select` | 默认 `full`；可选 `light`（50%，L∞ ≤ 8/255）、`balanced`（75%，L∞ ≤ 12/255）、`full`（100%，L∞ ≤ 16/255）、`compare`（三档全试对照） | 控制双流模式下的人像扰动强度；`caf` 模式忽略此项；`joint` 搭配拓展语音策略时仅支持 `full` |
| `audio_mode` | `select` | 默认 `round5`；可选 `round5`（第五轮终版 31 dB）、`dual_8khz`（抗 8 kHz 重采样 31 dB）、`anti_clip`（抗 ≤20 ms 剪辑 28 dB）、`spectral_mask`（STFT 频谱掩蔽 34 dB） | 选择主线保护方案或三项现实信道拓展策略 |

### 输出结果

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 受保护人像（`light.png` / `balanced.png` / `full.png` / `protected_portrait.png`） | PNG | 双流模式下注入 MIS 扰动后的 512×512 人像照片 |
| 受保护语音（`protected.wav` / `protected_<audio_mode>.wav`） | WAV（16 kHz PCM_16） | 注入 CAF 或拓展策略扰动后的驱动语音 |
| 对照合成视频（`clean.mp4` 及对应档位 `.mp4`） | MP4（H.264 + AAC） | 未保护基线与保护后经 Hallo 生成的 80 帧说话人像视频（纯语音拓展快跑模式仅返回语音与运行记录） |
| 客观指标报告（`metrics.json` / `summary_metrics.json` / `run_info.json`） | JSON | 记录 SyncNet 口型同步置信度、PESQ、I-SSIM、V-SSIM 或参数配置 |

## 5. 环境与安装

- **已验证系统与软件版本**：
  - GPU 推理端：Ubuntu 20.04 / 22.04，Python 3.10，PyTorch 2.4.1 + CUDA 12.1，FFmpeg（含 `libx264` 与 `aac`）；
  - 统一前端端：Node.js 20+（本机已验证 Node v26.5.0、npm 11.17.0）。
- **硬件与资源要求**：NVIDIA 单卡 GPU（显存 ≥ 24 GB），已在华为云 ModelArts Tesla V100-PCIE-32GB（实测峰值显存 18.74 GB）与 AutoDL 算力实例实测跑通；磁盘建议预留 ≥ 25 GB（代码 + 预训练权重）。
- **依赖文件位置**：算法依赖位于主仓库 [requirements.txt](https://github.com/panzhixin0650-droid/SyncBreaker/blob/3387dc5/requirements.txt) 与 [scripts/setup_cloud.sh](https://github.com/panzhixin0650-droid/SyncBreaker/blob/3387dc5/scripts/setup_cloud.sh)；前端依赖位于本仓库 [`package.json`](package.json)。
- **权重下载来源与放置位置**：
  - 方式 A（国内镜像自动拉取）：运行 `bash scripts/setup_cloud.sh`，自动通过 `hf-mirror.com` 拉取 Hallo、SD 1.5、Wav2Vec 2.0、InsightFace、SyncNet v2 与 `Kim_Vocal_2` 至主仓库 `assets/pretrained_models/` 与 `assets/metrics/`；
  - 方式 B（百度网盘离线单包，免跨境下载）：[SyncBreaker_Weights](https://pan.baidu.com/s/1s-qDmvJfVAsnt7P5Yfih8A?pwd=mw4f)（提取码 `mw4f`，含 `syncbreaker_weights.tar` 与 `SHA256SUMS.txt`），下载后传入 `WEIGHTS_ARCHIVE` 由同一脚本自动解压到目标目录。

按顺序执行以下命令准备算法环境与权重：

```bash
git clone https://github.com/panzhixin0650-droid/SyncBreaker.git
cd SyncBreaker
git checkout 3387dc5

# 方式 A：在线自动安装依赖并拉取公开权重
bash scripts/setup_cloud.sh

# 方式 B：使用百度网盘离线权重包（二选一）
# (cd /path/to/SyncBreaker_Weights && sha256sum -c SHA256SUMS.txt) && \
#   WEIGHTS_ARCHIVE=/path/to/SyncBreaker_Weights/syncbreaker_weights.tar bash scripts/setup_cloud.sh
```

## 6. 启动与运行

### 1. 启动算法适配服务

算法配置文件位于 [`public/methods/group_t003_syncbreaker.json`](public/methods/group_t003_syncbreaker.json)，默认连接地址为 `http://127.0.0.1:8025/process`（若算法部署在远程 GPU 服务器，可建立本地 SSH 端口转发 `ssh -L 8025:127.0.0.1:8025 <user>@<host>`，或在方法 JSON 中修改 `adapter.endpoint`）。

在已完成环境安装的 GPU 机器（且已检出本提交分支）中启动适配服务：

```bash
SYNCBREAKER_ROOT=/path/to/SyncBreaker \
python3 algorithms/group_t003_syncbreaker/adapter_server.py \
  --host 127.0.0.1 --port 8025 --jobs-dir /tmp/syncbreaker_platform_jobs
```

预期终端输出：

```text
SyncBreaker adapter listening on http://127.0.0.1:8025/process (root=/path/to/SyncBreaker)
```

可通过 `curl http://127.0.0.1:8025/health` 检查服务及权重状态（预期返回 `{"ok": true, "method_id": "group_t003_syncbreaker", "weights_ready": true}`）。

### 2. 启动统一前端并定位本组方法

在本仓库根目录执行：

```bash
npm install
npm run dev
```

打开浏览器访问终端输出的地址（默认 `http://localhost:5173/`），在方法集合列表中找到 **“SyncBreaker 多模态说话人像主动保护”**（分组“主动防御”），点击进入详情页 `#/methods/group_t003_syncbreaker`。

### 3. 首次运行示例素材与参数

- `portrait`：上传 [`public/samples/group_t003_syncbreaker/paper_portrait_clean.png`](public/samples/group_t003_syncbreaker/paper_portrait_clean.png)
- `audio`：上传 [`public/samples/group_t003_syncbreaker/paper_audio_clean.wav`](public/samples/group_t003_syncbreaker/paper_audio_clean.wav)
- 参数保持默认值：`mode = joint`、`strength = full`、`audio_mode = round5`（如需 15 秒内快速体验纯语音拓展保护，可改选 `mode = caf` 与 `audio_mode = dual_8khz`）

### 4. 结果查看、下载与运行文件清理

- **查看与下载**：处理完成后，前端自动展示受保护人像、受保护语音、对照 MP4 视频及 JSON 指标，所有结果通过 `http://127.0.0.1:8025/files/<job_id>/<filename>` 提供浏览器内预览与下载。
- **文件位置与清理**：任务临时目录位于 `--jobs-dir`（默认 `/tmp/syncbreaker_platform_jobs/<job_id>`），适配服务启动时及每次校验通过的 `POST /process` 请求都会自动清理超过 `--ttl-hours`（默认 24 小时）的过期目录；也可手动执行 `rm -rf /tmp/syncbreaker_platform_jobs/*` 立即清理。

### 5. 离线命令行入口

在主仓库 `SyncBreaker`（commit `3387dc5`）目录下可直接离线运行单样本完整优化与评测，或单独复现拓展一 8 kHz 重采样测试音频：

```bash
# 1) 单样本第五轮联合保护与评测（使用主仓库自带示例素材）
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
python3 -m syncbreaker.cli optimize \
  --config configs/round5_16of16.json \
  --image examples/demo_portrait.png \
  --audio examples/demo_audio_16k.wav \
  --output /tmp/syncbreaker_smoke

# 2) 拓展一纯语音双路径加固并导出 16→8→16 kHz 重采样测试音频（用于复现样例 4）
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
python3 -m syncbreaker.dual_path_8khz \
  --audio examples/demo_audio_16k.wav \
  --output /tmp/dual_eq_16k.wav \
  --models-dir assets/pretrained_models \
  --mode dual_eq_31 --emit-8k
```

## 7. 样例与实际结果

本仓库 `public/samples/group_t003_syncbreaker/` 目录共提供 6 组真实对应输入与实际输出（总大小约 3.9 MB，覆盖主线双流/人像/语音及全部三项拓展音频策略，单人 512×512 H.264/AAC 与 16 kHz PCM_16 编码，可直接在浏览器播放）：

| 样例 | 输入链接 | 输出链接 | 复现参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 双模态联合保护视频对比（论文图 5 同款） | [paper_clean_video.mp4](public/samples/group_t003_syncbreaker/paper_clean_video.mp4) | [paper_joint_video.mp4](public/samples/group_t003_syncbreaker/paper_joint_video.mp4) | `mode=joint`, `strength=full`, `audio_mode=round5` | 未保护基线口型同步清晰（Sync 6.64）；联合保护后嘴部开合显著锁死且伪造画面退化明显（Sync 0.54、V-SSIM 0.289） |
| 输入人像保真度对比 | [paper_portrait_clean.png](public/samples/group_t003_syncbreaker/paper_portrait_clean.png) | [paper_portrait_protected.png](public/samples/group_t003_syncbreaker/paper_portrait_protected.png) | `mode=joint`, `strength=full`, `audio_mode=round5` | L∞ ≤ 16/255 完整档位下平坦肤色与背景无明显块状伪影（I-SSIM 0.717、I-PSNR 29.74 dB） |
| 输入语音听感对比 | [paper_audio_clean.wav](public/samples/group_t003_syncbreaker/paper_audio_clean.wav) | [paper_audio_protected.wav](public/samples/group_t003_syncbreaker/paper_audio_protected.wav) | `mode=caf`, `strength=full`, `audio_mode=round5` | 31.0 dB 信噪比（PESQ 2.77），人声自然清晰，同时可穿透 Hallo 内置 `Kim_Vocal_2` 分离器 |
| 拓展一：8 kHz 重采样双路径加固（纯语音） | [resample_unhardened_8k.mp4](public/samples/group_t003_syncbreaker/resample_unhardened_8k.mp4) | [resample_dualpath_8k.mp4](public/samples/group_t003_syncbreaker/resample_dualpath_8k.mp4) | 平台接口：`mode=caf`, `strength=full`, `audio_mode=dual_8khz`（产出 16 kHz 保护语音）；重采样视频对照需结合离线 `--emit-8k` 与 Hallo 推理 | 原始输入为 `paper_portrait_clean.png` + `paper_audio_clean.wav`，零人像扰动经 16→8→16 kHz 重采样后，未加固版失守恢复口型（Sync 4.87），双路径 EOT 加固版仍维持抑制（Sync 0.99） |
| 拓展二：≤20 ms 剪辑随机 8 点加固（纯语音） | [clip_caf_moved.mp4](public/samples/group_t003_syncbreaker/clip_caf_moved.mp4) | [clip_random8_moved.mp4](public/samples/group_t003_syncbreaker/clip_random8_moved.mp4) | 平台接口：`mode=caf`, `strength=full`, `audio_mode=anti_clip`（产出 16 kHz 保护语音）；剪辑视频对照需离线对语音开头剪去 16.8 ms 后经 Hallo 推理 | `celeb_062954` 零人像扰动开头剪去 16.8 ms 后，旧版 CAF 失守恢复口型（Sync 6.58），28 dB 随机 8 点方案仍有效抑制（Sync 2.12，降幅 67.8%） |
| 拓展三：34 dB STFT 频谱掩蔽音质对比（纯语音） | [spectral_uniform_34db.wav](public/samples/group_t003_syncbreaker/spectral_uniform_34db.wav) | [spectral_masked_34db.wav](public/samples/group_t003_syncbreaker/spectral_masked_34db.wav) | `mode=caf`, `strength=full`, `audio_mode=spectral_mask`（由相同 `celeb_062954` 原声分别经不加权与 STFT 掩蔽生成） | 同为 34.0 dB 信噪比预算，STFT 掩蔽将扰动集中到强语音段（前 10% 强能格占比 6.6%→25.2%），停顿处底噪显著减轻（PESQ 3.18→3.65），同时保持口型抑制（Sync 1.93 vs 原声 6.80） |

**100 对公开数据集主表复现汇总（第五轮，16/16 项均优于原论文，与正式报告及主仓库 `results/round5_16of16_100pairs.json` 完全一致）**：

- **HDTF（50 对）**：生成视频保护 Sync 0.896（↓，论文 1.070）、FID 308.21（↑，论文 204.28）、V-SSIM 0.289（↓，论文 0.560）、V-PSNR 18.83 dB（↓，论文 22.98）；输入素材保真 I-SSIM 0.707（↑，论文 0.660）、I-PSNR 29.75 dB（↑，论文 29.59）、PESQ 2.93（↑，论文 2.45）、SNR 31.00 dB（↑，论文 26.53）。
- **CelebA-HQ + LibriSpeech（50 对）**：生成视频保护 Sync 0.827（↓，论文 0.850）、FID 223.70（↑，论文 210.43）、V-SSIM 0.356（↓，论文 0.460）、V-PSNR 19.31 dB（↓，论文 19.98）；输入素材保真 I-SSIM 0.719（↑，论文 0.690）、I-PSNR 29.74 dB（↑，论文 29.56）、PESQ 2.99（↑，论文 1.63）、SNR 31.00 dB（↑，论文 24.86）。

## 8. 验证与已知限制

- **已执行的验证**：
  - 统一前端契约测试与生产构建：`npm test` 与 `npm run build` 全部通过；
  - 浏览器页面验证：方法卡片检索、详情页刷新恢复、6 组音视频/图像样例播放预览、缺失素材及参数提示均验证正常；
  - 适配接口验证：完成 `GET /health`、`OPTIONS /process` CORS 预检、参数越界 422 返回、缺少权重 503 提示与 `/files/<job_id>/<filename>` 资源读取自测；
  - GPU 端到端实测：华为云 ModelArts Tesla V100 32GB 及 AutoDL 单卡完成第五轮全流程优化、80 帧渲染与指标评测。
- **接口可用性**：本方法依赖 ≥24 GB 显存 GPU，不提供长期常驻公网推理接口；评测时按第 5、6 节在本地/云端 GPU 启动 `adapter_server.py` 即可按需对接前端。
- **已知限制**：
  1. 语音长度须不少于 3.2 秒，超长语音默认截取前 3.2 秒（对应 Hallo 80 帧）；人像须包含可检测正面人脸；
  2. 白盒优化以公开版 Hallo（SD 1.5 + Wav2Vec 2.0）为代理模型，对未见架构或闭源商业模型的黑盒迁移效果存在衰减；
  3. 完整双流优化与 80 帧渲染耗时约 5–12 分钟（取决于显卡型号），纯语音拓展快跑约 15–30 秒；单进程通过排他锁串行调度 GPU 任务以避免 OOM；
  4. 在前端点击取消会立即中止浏览器等待并关闭 HTTP 连接；由于后端采用阻塞式子进程串行执行，已进入执行中的任务会运行至当前任务结束或报错后释放锁，失败日志会写入 `<job_dir>/error.log`，过期任务目录由服务启动及后续请求按 24 小时 TTL 自动回收或手动删除。

## 9. 附加文档

- [适配服务使用说明](algorithms/group_t003_syncbreaker/README.md)
- [方法声明配置（group_t003_syncbreaker.json）](public/methods/group_t003_syncbreaker.json)
- [平台原始说明（保留备份）](docs/平台原始说明.md)
- [SyncBreaker 独立算法主仓库 README（commit 3387dc5）](https://github.com/panzhixin0650-droid/SyncBreaker/blob/3387dc5/README.md)
- [净化测试与消融实验汇总（主仓库）](https://github.com/panzhixin0650-droid/SyncBreaker/blob/3387dc5/results/PURIFICATION_AND_ABLATION_SUMMARY.md)
