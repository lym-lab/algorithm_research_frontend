# A092：DiffVC+ 说话人匿名化复现

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A092（单人组） |
| 选题名称 | DiffVC+：基于扩散语音转换的说话人匿名化（Interspeech 2024 非开源论文复现） |
| 成员 | 宋昊润（单人完成全部建模、训练、评测、云端部署与前端接入） |
| 方法 ID | `a092_diffvc_plus` |
| 算法源码仓库 | `https://github.com/songhaorun/a092-diffvc-plus` |
| 离线权重下载（百度网盘） | [A092-DiffVC-离线推理权重.zip](https://pan.baidu.com/s/1bsjfPHyjBtHI3MTmFfcBuA?pwd=rxei)（提取码：`rxei`） |
| 公网推理服务 | `http://124.70.82.125:7860`（健康检查 `/health`，平台接口 `/api/platform/process`） |

本项目复现 Interspeech 2024 非开源论文 **DiffVC+**，解决语音分享中的说话人身份隐私泄露问题。输入一段清晰英语源语音（WAV/FLAC/OGG，最长 15 秒），在保留原句语义内容与韵律轮廓的前提下，将说话人声纹替换为指定参考录音或 VAE 随机生成的虚拟身份，输出 22.05 kHz 单声道 WAV 语音及本次推理参数摘要。

## 2. 论文与代码来源

- **主论文**：Huang F., Zeng K., Zhu W., *DiffVC+: Improving Diffusion-based Voice Conversion for Speaker Anonymization*, Interspeech 2024, [ISCA Archive (DOI: 10.21437/Interspeech.2024-502)](https://www.isca-archive.org/interspeech_2024/huang24_interspeech.html) · [作者试听页](https://huangf79.github.io/diffvc-plus-demo/)
- **复用的基线与冻结编码器**：
  - 原版 DiffVC（Huawei Speech-Backbones，提交 `7782c7a223dd25df47b4538698ee9756774e2924`）：[GitHub](https://github.com/huawei-noah/Speech-Backbones/tree/7782c7a223dd25df47b4538698ee9756774e2924/DiffVC)
  - 冻结内容编码器 ContentVec（legacy-500 PyTorch 权重）：[ContentVec](https://github.com/auspicious3000/contentvec) · [HuggingFace 权重](https://huggingface.co/lengyue233/content-vec-best)
  - 评估组件：Whisper base.en、CREPE tiny、SpeechBrain ECAPA-TDNN、UTMOS22 strong ONNX

## 3. 本组实现内容

在无官方开源代码条件下，从零复现了 DiffVC+ 全套架构（Base 117.18M、Light 26.39M、Decoupled 零卷积控制分支、身份生成 VAE），并在华为云 V100 上完成 **Base 与 Light 两套模型在完整 VCTK（98 人、39,700 段）上的 100 轮（248,200 步）训练**；针对课程统一前端规范在 `app.py` 中实现了 `/api/platform/process` 同步 HTTP 接口、结果文件缓存端点 `/api/platform/artifacts/<token>/<name>`、实时进度查询 `/api/progress/<job_id>` 与完整 CORS 跨域支持。

| 功能 | 完成状态 | 核心实现与验证 |
| --- | --- | --- |
| DiffVC+ Base / Light / Decoupled / 身份 VAE 实现 | 已完成 | `diffvc_plus.py`、`identity.py`、`check_methods.py` |
| 云端 V100 100 轮 Base 训练与 450 组正式评测 | 已完成 | `weights/base-cloud-100ep.pt`（24.51 h），450 组 WER-txt 2.38%、FRR 99.33%、UTMOS 3.889 |
| 云端 V100 100 轮 Light 训练与整句/分块评测 | 已完成 | `weights/light-cloud-100ep.pt`（17.82 h，−77.5% 参数），50 组整句/分块 WER-txt 3.62% / 2.32% |
| 拓展实验：EG 16 候选最远声纹筛选 | 已完成 | 独立 ECAPA 源声相似度显著下降 0.037（2,000 次说话人 Bootstrap 95% CI 完全 < 0） |
| 华为云公网服务与课程统一前端接入 | 已完成 | `http://124.70.82.125:7860`（启用 `DIFFVC_ONLINE_ONLY=1`，仅 5 种正式/官方模式） |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `source` | 音频（`audio/*`，WAV/FLAC/OGG） | 是 | 待匿名化源语音，最大 20 MB，网页端最长 15 秒 |
| `reference` | 音频（`audio/*`，WAV/FLAC/OGG） | 否 | 参考目标说话人语音；选择 VAE 随机身份模式时可留空 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | `select` | 默认 `cloud-reference`（线上 5 种正式模式） | 云端 100 轮 Base（参考/随机）、云端 100 轮 Light（整句/分块）、官方预训练 DiffVC 基线 |
| `steps` | `integer` | 默认 `30`（1–100） | 零均值 VP 扩散最大似然逆采样步数（公网 CPU 建议 10 步快速体验） |
| `seed` | `integer` | 默认 `3700`（0–2147483647） | 控制扩散噪声与 VAE 随机身份采样，固定可复现 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名化输出音频 | WAV（22.05 kHz, PCM-16） | 替换说话人身份后的合成语音 |
| 本次推理参数与状态摘要 | JSON | 记录实际模式、权重名、步数、种子、设备与推理耗时 |

## 5. 启动与体验

公网推理服务已部署于华为云（`http://124.70.82.125:7860`），前端无需本地启动后端即可直接调用：

```bash
npm install
npm run dev
```

打开页面后，在“方法集合”选择 **「DiffVC+ 说话人匿名化」**，上传 `public/samples/a092_diffvc_plus/source_p225_002.wav` 与 `reference_p228_006.wav`（或仅上传源语音并切换为 `cloud-generated`），点击「开始处理」即可在线试听并下载结果。

方法配置文件位置：[public/methods/a092_diffvc_plus.json](public/methods/a092_diffvc_plus.json)

## 6. 样例与实际结果

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| Base 参考匿名化（p225 → p228） | [source_p225_002.wav](public/samples/a092_diffvc_plus/source_p225_002.wav) + [reference_p228_006.wav](public/samples/a092_diffvc_plus/reference_p228_006.wav) | [output_cloud_reference.wav](public/samples/a092_diffvc_plus/output_cloud_reference.wav) | `mode=cloud-reference, steps=30, seed=3700` | Whisper 0 词错（WER 0%）、ρF0 0.957、UTMOS 4.004、ECAPA 拒识原人 |
| VAE 随机身份匿名化（p225） | [source_p225_002.wav](public/samples/a092_diffvc_plus/source_p225_002.wav) | [output_cloud_generated.wav](public/samples/a092_diffvc_plus/output_cloud_generated.wav) | `mode=cloud-generated, steps=30, seed=3700` | 无需参考录音即可替换为虚拟说话人音色 |
| Light 分块转换（p225 → p228） | [source_p225_002.wav](public/samples/a092_diffvc_plus/source_p225_002.wav) + [reference_p228_006.wav](public/samples/a092_diffvc_plus/reference_p228_006.wav) | [output_light_cloud_stream.wav](public/samples/a092_diffvc_plus/output_light_cloud_stream.wav) | `mode=light-stream, steps=30, seed=3700` | 云端 100 轮 Light（26.39M，−77.5% 参数）：0 词错、ρF0 0.773、UTMOS 3.561 |

- **450 组正式对比（同一本地评估器）**：云端 100 轮 Base 取得 **WER-txt 2.38%**、**WER-src 2.36%**、**ρF0 0.792**、**FRR 99.33%**、**目标相似度 0.793**、**UTMOS 3.889**、**固定目标 EER 26.79%**；同 450 组官方预训练 DiffVC 基线为 **22.91% / 22.98% / 0.401 / 99.33% / 0.816 / 3.809 / 31.35%**。
- **Light 100 轮（50 组测试）**：整句 **WER-txt 3.62%、ρF0 0.790、FRR 100%、UTMOS 3.712**；128 帧分块 **WER-txt 2.32%、ρF0 0.821、FRR 100%、UTMOS 3.542**。

## 7. 验证与已知限制

- 已完成 `npm test`（7/7 契约与自定义方法测试通过）、`npm run build` 生产构建，以及公网 `http://124.70.82.125:7860` 的 `/health`、CORS、`light-stream` 与实时进度接口实测。
- **已知限制**：模型面向英文清晰朗读语音训练，中文或强噪声环境未专门适配；Light 分块当前为离线窗口解码，非麦克风实时流式。
- **公网耗时参考（4 vCPU / 8 GiB CPU，3.94 秒音频）**：Light 10 步约 15 秒；Base 10 步约 32 秒、30 步约 89 秒。单任务加锁串行处理，结果缓存 30 分钟或 64 组后自动清理。
