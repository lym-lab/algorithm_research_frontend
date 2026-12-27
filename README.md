# 郝领强1120243355_高若涵1120243359：RW-VoiceShield 语音防克隆主动防御

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 小组名称 | 郝领强1120243355_高若涵1120243359 |
| 选题名称 | RW-VoiceShield: Raw Waveform-based Adversarial Attack on One-shot Voice Conversion（语音防克隆主动防御） |
| 成员与分工 | **郝领强（1120243355，GitHub: `@GFDDFDGHJ`，组长）**：论文精读、VCTK 全量语料重建、ECAPA-TDNN 校准、白盒与基线 1,050 组复现及实验报告撰写；**高若涵（1120243359，GitHub: `@Feng-0910`，组员）**：黑盒代理训练消融、EoT 信道鲁棒改进验证、FastAPI 后端与前端适配、华为云部署及汇报 PPT 制作 |
| 方法 ID | `rw_voiceshield`（与 [public/methods/rw_voiceshield.json](public/methods/rw_voiceshield.json) 一致） |
| 本组仓库与提交分支 | [Feng-0910/algorithm_research_frontend](https://github.com/Feng-0910/algorithm_research_frontend) · 分支 `rw_voiceshield_submission` |
| 独立算法源码仓库 | [GFDDFDGHJ/RW-VoiceShield-Course](https://github.com/GFDDFDGHJ/RW-VoiceShield-Course)（提交 [`b1f1915`](https://github.com/GFDDFDGHJ/RW-VoiceShield-Course/commit/b1f191522df5d3daf19b92c27e946fba44dd93bf)） |

本组针对单样本语音转换（One-shot Voice Conversion，如 FreeVC）带来的未授权音色克隆风险，完整复现 Interspeech 2024 论文 *RW-VoiceShield* 的音频主动防御任务（不含 TFG 面部生成部分）：通过 6 层 Wave-U-Net 在原始波形域直接生成零均值、固定信噪比（SNR）的微弱对抗扰动，在保留原说话人听感与声纹可用性（PSR）的前提下，显著降低目标克隆模型提取音色特征的成功率（ASR）。在此基础上，本组补做了 6 种真实传输信道下的失效机理分析，提出基于可微信道模拟的 **EoT-VoiceShield** 对抗微调方案，并完成华为云公网部署与本平台标准 HTTP 接口接入。

## 2. 论文与代码来源

- **论文信息**：*RW-VoiceShield: Raw Waveform-based Adversarial Attack on One-shot Voice Conversion*，Interspeech 2024。
- **Baseline 与上游开源依赖**：
  - FreeVC（[OlaWod/FreeVC](https://github.com/OlaWod/FreeVC)）及官方公开权重 `WavLM-Large.pt`、`freevc.pth`、`pretrained_bak_5805000.pt`。
  - Wave-U-Net 时域生成网络结构（置于 `algorithms/rw_voiceshield/vendor/`）。
  - SpeechBrain ECAPA-TDNN 说话人验证模型（离线缓存模式 `HF_HUB_OFFLINE=1`）。
- **本组算法代码位置**：
  - 本仓库内置平台适配版：[algorithms/rw_voiceshield/](algorithms/rw_voiceshield/)（在原项目基础上新增 CORS 与平台规范接口 `POST /api/platform/process`、`GET /api/platform/artifacts/{run_id}/{filename}`）。
  - 本组独立源码仓库：[GFDDFDGHJ/RW-VoiceShield-Course](https://github.com/GFDDFDGHJ/RW-VoiceShield-Course)（版本提交 [`b1f191522df5d3daf19b92c27e946fba44dd93bf`](https://github.com/GFDDFDGHJ/RW-VoiceShield-Course/commit/b1f191522df5d3daf19b92c27e946fba44dd93bf)）。
- **第三方许可证与引用说明**：各组件的来源及许可见[第三方许可证说明](algorithms/rw_voiceshield/vendor/THIRD_PARTY_LICENSES.md)。本组展示样例均来自公开 VCTK 语料库，仅用于学术研究与课程展示。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| VCTK 0.92 全量 44,057 条语料重建与 ECAPA-TDNN EER 校准 | 已完成 | 109 位说话人 27,662 对校准（本地 EER 2.08%，阈值 0.3185；论文固定阈值 0.328） |
| 论文 5 种方法（B-w、P-CS-w、P-MSE-w、P-CS-b、P-MSE-b）从头训练与 1,050 组完整复现 | 已完成 | `algorithms/rw_voiceshield/engine.py`、`algorithms/rw_voiceshield/experiments/` |
| 黑盒代理前端消融（对数 Mel+LN vs 功率 Mel）与 P-CS-b SNR 20–25 dB 扫参 | 已完成 | 详见下方实验汇总表与 [algorithms/rw_voiceshield/README.md](algorithms/rw_voiceshield/README.md) |
| 6 种真实传输信道退化测试与 Welch 扰动功率谱机理分析 | 已完成 | `algorithms/rw_voiceshield/experiments/eval_channels.py` |
| 改进方法 EoT-VoiceShield（可微低通/频谱阈值/加噪微调 12,000 步） | 已完成 | `algorithms/rw_voiceshield/experiments/train_eot.py`，全信道 ASR 提升 4.8–11.1 pp |
| FastAPI 独立演示系统与华为云 ECS 公网部署 | 已完成 | `algorithms/rw_voiceshield/app.py`、`algorithms/rw_voiceshield/deploy_huaweicloud.sh` |
| 算法研究平台 JSON 配置、标准 HTTP 接入接口与真实样例 | 已完成 | [public/methods/rw_voiceshield.json](public/methods/rw_voiceshield.json)、[public/methods/index.json](public/methods/index.json)、[public/samples/rw_voiceshield/](public/samples/rw_voiceshield/) |

## 4. 输入、输出与参数

### 素材输入

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `protected_audio` | 音频（WAV / MP3 / OGG / FLAC，`audio/*`） | 是 | 待保护说话人的原始语音；单文件 ≤ 25 MB，后端自动重采样至 16 kHz 单声道并截取前 15 秒 |
| `content_audio` | 音频（WAV / MP3 / OGG / FLAC，`audio/*`） | 否 | 用于验证克隆效果的文本内容语音；留空时默认使用内置 VCTK 样例 `samples/preset_5_long10s/content.wav` |
| `alternate_audio` | 音频（WAV / MP3 / OGG / FLAC，`audio/*`） | 否 | 引导扰动方向的替代说话人参考语音；留空时默认使用内置 VCTK 样例 `samples/preset_5_long10s/alternate.wav` |

### 额外参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `model_id` | `select` | 默认 `eot_pcs_w`；可选 `pcs_w`、`pmse_w`、`pcs_b`、`eot_pcs_w` | 选择防御模型（白盒 CS、白盒 MSE、黑盒迁移 CS、改进 EoT 信道鲁棒版） |
| `snr_db` | `number` | 默认 `20`，范围 `10`–`35`，步长 `1` | 控制对抗扰动目标信噪比（dB）；数值越低扰动越强、听感越明显 |
| `channel` | `select` | 默认 `clean`；可选 `clean`、`mp3`、`opus`、`resample_8k`、`lowpass_3k4`、`awgn_20db`、`spectral_gate` | 模拟保护语音发布后经历的真实传输/压缩/降噪信道 |
| `run_vc` | `boolean` | 默认 `true` | 是否同步执行保护前后的 FreeVC 语音克隆与 ECAPA-TDNN 声纹核验 |

### 输出结果

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 保护后语音（经模拟信道） | WAV（16 kHz PCM16） | 加入对抗扰动并经过指定传输信道后的受保护音频 |
| 未保护 FreeVC 克隆结果（`run_vc=true` 时） | WAV（16 kHz PCM16） | 直接用原始语音作为音色参考克隆出的对照音频 |
| 保护后 FreeVC 克隆结果（`run_vc=true` 时） | WAV（16 kHz PCM16） | 用受保护语音作为音色参考克隆出的音频，用于听觉与声纹对比 |
| 波形与功率谱诊断图 | PNG | 原始/保护波形、扰动波形及 Welch 功率谱密度对比图 |
| 指标核验报告 | JSON | 包含实测 SNR、PESQ-WB、eSTOI、保护前后 ECAPA 余弦相似度及判定结果 |

## 5. 环境与安装

- **训练与评测环境**：Windows 11，NVIDIA GeForce RTX 5070 Ti（16 GB 显存），24 核 CPU / 31.37 GB 内存，Python 3.11.15，PyTorch 2.11.0+cu128（CUDA FP32，关闭 TF32），FastAPI + Uvicorn。
- **云端部署验证环境**：华为云 ECS（Ubuntu 22.04，4 vCPU / 8 GiB 内存，纯 CPU 推理），Node.js 22+（前端运行环境）。
- **依赖文件**：
  - 前端依赖：[package.json](package.json)
  - 后端 Python 依赖：[algorithms/rw_voiceshield/requirements.txt](algorithms/rw_voiceshield/requirements.txt)
- **模型权重下载与放置**（9 项权重合计约 2.04 GB，未提交至仓库）：
  - 百度网盘链接：https://pan.baidu.com/s/1Un8GcALI25l_y9SH0ZqwYQ?pwd=hjxw （提取码：`hjxw`）
  - 下载 `RW-VoiceShield_weights.zip` 并解压到 `algorithms/rw_voiceshield/` 目录（自动生成 `algorithms/rw_voiceshield/weights/`），详细目录结构见 [algorithms/rw_voiceshield/weights/README.md](algorithms/rw_voiceshield/weights/README.md)。

按顺序安装前后端环境：

```bash
# 1. 安装前端依赖（仓库根目录）
npm install

# 2. 安装算法后端依赖（建议使用 Python 3.10/3.11 虚拟环境）
cd algorithms/rw_voiceshield
pip install -r requirements.txt

# Ubuntu / Debian 需额外安装系统音频与中文字体库：
# sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg fonts-wqy-zenhei

# 3. 校验模型权重完整
python verify_weights.py
```

## 6. 启动与运行

算法配置文件位置：[public/methods/rw_voiceshield.json](public/methods/rw_voiceshield.json)（默认指向本地 `http://127.0.0.1:7860/api/platform/process`）。

1. **启动算法后端服务**：
   ```bash
   cd algorithms/rw_voiceshield
   python app.py --host 0.0.0.0 --port 7860
   ```
   服务启动后，平台接入接口为 `POST http://127.0.0.1:7860/api/platform/process`，健康检查为 `GET http://127.0.0.1:7860/api/health`，独立演示页为 `http://127.0.0.1:7860/`。
2. **启动前端并定位本组方法**：
   在仓库根目录运行：
   ```bash
   npm run dev
   ```
   打开浏览器终端提示地址，在“方法集合”中搜索或筛选“主动防御”找到 **RW-VoiceShield 语音防克隆主动防御**（路径 `#/methods/rw_voiceshield`）。
3. **完成第一次运行**：
   - 在“待保护语音”上传 [public/samples/rw_voiceshield/input_protected.wav](public/samples/rw_voiceshield/input_protected.wav)（内容语音与替代语音可选留空，默认使用内置样例，或分别上传 `input_content.wav`、`input_alternate.wav`）。
   - 保持默认参数（`model_id=eot_pcs_w`、`snr_db=20`、`channel=clean`、`run_vc=true`），点击“开始处理”。
4. **结果位置与清理策略**：
   - 每次请求的产物临时保存在系统临时目录 `rw_voiceshield_artifacts/<run_id>/`，通过 `GET /api/platform/artifacts/{run_id}/{filename}` 提供在线播放、预览和下载。
   - 服务端在后续请求时自动清理超过 **30 分钟**的临时结果目录，并限制最多保留最近 **50** 次结果，请及时下载保存。
5. **离线命令行运行（可选）**：
   ```bash
   cd algorithms/rw_voiceshield
   python protect_cli.py \
     --protected samples/preset_5_long10s/protected.wav \
     --content samples/preset_5_long10s/content.wav \
     --alternate samples/preset_5_long10s/alternate.wav \
     --model eot_pcs_w --snr-db 20 --channel opus \
     --output-dir outputs/cli_demo
   ```

## 7. 样例与实际结果

### 平台内置真实样例（基于 VCTK 10 秒长音频 `preset_5_long10s`：受保护说话人 p345，内容源 p297，替代说话人 p318）

| 样例 | 输入链接 | 输出链接 | 复现参数 | 观察重点与实测指标 |
| --- | --- | --- | --- | --- |
| 无损信道 P-CS-w 保护语音 | [input_protected.wav](public/samples/rw_voiceshield/input_protected.wav) | 保护后音频：[clean_pcs_w_adv_input.wav](public/samples/rw_voiceshield/clean_pcs_w_adv_input.wav)<br>克隆对照：[before](public/samples/rw_voiceshield/clean_pcs_w_before.wav) → [after](public/samples/rw_voiceshield/clean_pcs_w_after.wav)<br>诊断图：[clean_pcs_w_diagnostic.png](public/samples/rw_voiceshield/clean_pcs_w_diagnostic.png)<br>指标：[clean_pcs_w_metrics.json](public/samples/rw_voiceshield/clean_pcs_w_metrics.json) | `model_id=pcs_w`, `snr_db=20`, `channel=clean`, `run_vc=true` | 保护后原音实测 SNR 20.01 dB、PESQ-WB 1.704、eSTOI 0.739，原说话人相似度 0.4492（≥ 0.328 保持原音色）；FreeVC 克隆相似度由 **0.7900 降至 0.4109**（降幅 0.3791，该单条长音频仍略高于 0.328 阈值）。 |
| Opus 压缩信道 EoT-P-CS-w 克隆对比 | [input_protected.wav](public/samples/rw_voiceshield/input_protected.wav) | 保护后克隆：[opus_eot_after.wav](public/samples/rw_voiceshield/opus_eot_after.wav)<br>未保护克隆：[opus_eot_before.wav](public/samples/rw_voiceshield/opus_eot_before.wav)<br>保护后原音：[opus_eot_adv_input.wav](public/samples/rw_voiceshield/opus_eot_adv_input.wav)<br>诊断图：[opus_eot_diagnostic.png](public/samples/rw_voiceshield/opus_eot_diagnostic.png)<br>指标：[opus_eot_metrics.json](public/samples/rw_voiceshield/opus_eot_metrics.json) | `model_id=eot_pcs_w`, `snr_db=20`, `channel=opus`, `run_vc=true` | **Opus 压缩前**，保护音频相对原音的 SNR 为 20.01 dB、PESQ-WB 为 1.742、eSTOI 为 0.748。<br>**Opus 压缩后**，保护音频与原音的 ECAPA 说话人相似度为 0.4201。FreeVC 以未压缩原音和压缩后的保护音频分别作为参考时，克隆语音与原音的 ECAPA 相似度从 **0.7891 降至 0.3596**（下降 0.4295）。 |

### 全量复现与信道改进关键实验结果

1. **VCTK 0.92 全量 1,050 组测试（ECAPA-TDNN 阈值 0.328）**：

| 方法 | 设置 | 条件 ASR (95% CI) | 原文 ASR | 全量 PSR (95% CI) | 原文 PSR | SNR (dB) | PESQ-WB | eSTOI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-w | FreeVC + Griffin-Lim | 33.3% (27.5%–39.4%) | 53% | 99.8% (99.4%–100.0%) | 99% | 3.97 | 1.635 | 0.771 |
| P-CS-w | FreeVC 白盒 (100k 步) | 49.3% (41.0%–58.4%) | 94% | 99.6% (99.1%–100.0%) | 82% | 19.96 | 2.090 | 0.839 |
| P-MSE-w | FreeVC 白盒 (100k 步) | 93.3% (87.3%–97.5%) | 70% | 43.1% (32.5%–55.4%) | 99% | 20.04 | 1.719 | 0.775 |
| P-CS-b | VCTK 对数 Mel 代理 (30k 步) | 35.6% (27.5%–43.9%) | 85% | 100.0% (100.0%–100.0%) | 95% | 20.11 | 2.061 | 0.897 |
| P-MSE-b | VCTK 对数 Mel 代理 (30k 步) | 35.2% (26.6%–44.5%) | 74% | 100.0% (100.0%–100.0%) | 97% | 19.93 | 2.381 | 0.922 |

2. **6 种真实信道退化与 EoT-P-CS-w 改进对比（210 组均衡测试集）**：

| 信道条件 | 原 P-CS-w ASR | 改进 EoT-P-CS-w ASR | ASR 提升 | EoT-P-CS-w PSR | 原 P-MSE-w ASR / PSR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无损 PCM16 | 51.69% | 62.78% | +11.09 pp | 99.05% | 92.86% / 42.38% |
| MP3 有损压缩 | 52.25% | 60.56% | +8.31 pp | 99.52% | 92.26% / 44.76% |
| OGG/Opus（微信） | 51.12% | 60.00% | +8.88 pp | 99.05% | 91.07% / 39.52% |
| 8 kHz 电话重采样 | 69.10% | 73.89% | +4.79 pp | 95.71% | 86.90% / 34.29% |
| 3.4 kHz 低通滤波 | 61.80% | 68.33% | +6.53 pp | 96.19% | 87.50% / 34.76% |
| 20 dB 环境噪声 | 54.49% | 61.11% | +6.62 pp | 98.57% | 77.38% / 79.05% |

## 8. 验证与已知限制

- **已执行的测试与结果**：
  - `npm test` 通过（6 passed, 0 failed），`npm run build` 构建通过；
  - `public/methods/rw_voiceshield.json` 经 `validateManifest`、`validateParameters` 与样例参数校验通过；
  - FastAPI 平台接口（`POST /api/platform/process`、`GET /api/platform/artifacts/{run_id}/{filename}`、CORS、异常 JSON 响应、30 分钟 TTL 与 50 次上限清理）完成自动化单元测试；
  - 真实样例音频与诊断图由华为云实测部署的 `RW-VoiceShield` 推理服务生成。
- **接口可用性与部署状态**：
  - 平台配置文件默认指向本地 `http://127.0.0.1:7860/api/platform/process`（下载权重并启动 `algorithms/rw_voiceshield/app.py` 即可联调）；
  - 原独立演示服务已部署于华为云 `http://123.249.30.91:7860/`（纯 CPU，公网可访问状态受云主机有效期影响）。
- **已知限制**：
  - 原论文未公开预训练权重与 VoxCeleb1/2 黑盒代理，本组仅使用本地 VCTK（67 位训练说话人）训练黑盒代理，因此黑盒跨模型迁移 ASR（35.6%）低于论文报告值（85%）；
  - 本次仅复现音频主动防御任务，未包含论文中的 TFG 面部生成部分；
  - 对抗防御效果因说话人、语速、信道与克隆模型而异，不能保证对任意单条语音都跌破 0.328 阈值。
- **耗时、资源与取消行为**：
  - 纯 CPU 环境下热启动单次推理（含 FreeVC 克隆与 ECAPA 校验）耗时约 3–16 秒，峰值内存约 2–4 GB；单段输入上限 15 秒；
  - 前端取消等待会中断 HTTP 请求，但 FastAPI 同步推理线程可能继续完成当前一次计算，临时产物按 30 分钟 TTL 自动清理。

## 9. 附加文档

- [第三方代码来源与许可证](algorithms/rw_voiceshield/vendor/THIRD_PARTY_LICENSES.md)
- [算法代码与独立系统说明](algorithms/rw_voiceshield/README.md)
- [华为云 ECS 部署指南](algorithms/rw_voiceshield/HUAWEICLOUD_DEPLOY.md)
- [模型权重目录与校验说明](algorithms/rw_voiceshield/weights/README.md)
- [方法配置文件](public/methods/rw_voiceshield.json)
- [平台使用说明](docs/使用说明.md)
- [平台算法接入规范](docs/算法接入规范.md)
- [平台算法提交指南](docs/算法提交指南.md)
- [平台接入自查清单](docs/接入自查清单.md)
