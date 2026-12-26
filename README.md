# A048 组：XAttnMark 音频水印复现

## 1. 小组与项目

| 项目 | 内容 |
| --- | --- |
| 组号 | A048 |
| 选题 | XAttnMark 音频水印复现 |
| 方法 ID | group_a048_xattnmark_audio |
| 本组仓库与分支 | [Variate123/algorithm_research_frontend · xattnmark-integration](https://github.com/Variate123/algorithm_research_frontend/tree/xattnmark-integration) |

| 成员 | GitHub | 分工 |
| --- | --- | --- |
| 喻祖源 | [yuzuyuan](https://github.com/yuzuyuan) | 复现训练 |
| 沈梓源 | [Variate123](https://github.com/Variate123) | 评测与部署 |

本项目将复现模型接入课程「算法研究平台」。用户上传音频后可以写入一个 16 位消息，下载带水印的 WAV，再重新上传并回读核对。使用已有水印音频时，也可单独运行检测。

## 2. 论文与代码来源

- 论文为 Yixin Liu、Lie Lu、Jihui Jin、Lichao Sun 和 Andrea Fanelli 的《XAttnMark: Learning Robust Audio Watermarking with Cross-Attention》（2025 年预印本，本次对照 v3）。[arXiv 论文](https://arxiv.org/abs/2502.04230v3)
- 平台前端基于课程上游代码的 bc0f399。SEANet 相关组件参考 Meta AudioCraft，随源码保留第三方许可。[课程上游版本](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7) · [AudioCraft](https://github.com/facebookresearch/audiocraft) · [第三方许可证](algorithms/group_a048_xattnmark_audio/inference/xattnmark_repro/vendor/LICENSE)
- 发布的权重为本组 `paper-fast-119/full` 的 73,000 步 EMA 导出。生成端的时序调制矩阵 `W_M` 与检测端的解调矩阵 `W_dem` 分别初始化。SEANet 解码器采用等相位初始化，检测器上采样层使用 `coherent_fan`。骨干与论文仍有结构差异。 [课程服务源码](algorithms/group_a048_xattnmark_audio/) · [训练源码与版本说明](docs/group-a048-training.md)

## 3. 本组实现内容

| 功能 | 完成情况与验证 |
| --- | --- |
| 论文核心模块 | 复现共享消息嵌入、时间调制、交叉注意力和 TF 掩蔽训练。完整模型与四组消融各训练 73,000 步。 |
| 水印写入与检测 | 支持按秒写入 16 位消息，导出 PCM16 WAV 后重新检测。支持上传已有音频进行独立检测。 |
| 课程页面接入 | 方法加入课程目录，使用平台已有的样例、文件上传、参数、试听及下载组件。后端接收 multipart 请求，并返回 WAV 和 JSON 下载地址。 |
| 评测与案例 | 提供 MusicCaps 的 16 种编辑结果、音质与架构消融图表、真实输入输出。另有 137 项计划补充评测，其中 135 项已完成。 |
| 华为云部署 | 课程前端和模型服务已在 ECS 搭建并完成样例写入、下载与重传检测。网页通过 SSH 隧道访问，当前演示使用 CPU 推理。 |

## 4. 输入、输出与参数

| 输入字段 | 类型 | 必填 | 限制 |
| --- | --- | --- | --- |
| input_file | WAV 音频 | 是 | 16 kHz、单声道、PCM16，1–60 秒，最多 2 MiB |

| 参数字段 | 类型 | 默认值与范围 | 用途 |
| --- | --- | --- | --- |
| mode | 选项 | embed 或 detect，默认 embed | 写入并回读，或仅检测 |
| message | 整数 | 0–65535，留空使用 2026 | 写入的 16 位消息；仅检测时不使用 |
| reduced_strength | 开关 | 默认关闭（1.0 倍），开启为 0.5 倍 | 降低嵌入时的水印幅度；仅检测时不使用 |

写入返回带水印的 WAV 和 JSON 检测报告。仅检测返回 JSON 报告。现场使用 PaperFast Full 的 identity 阈值 `0.9938837289810181`。检出后返回回读整数；未检出时消息为 `null`。写入报告中的 `verified` 表示导出的 WAV 被检出，且回读值等于写入值。

## 5. 环境与安装

云端运行环境为华为云 ECS、Ubuntu 22.04、Python 3.10 和 CPU 模式的 PyTorch 2.5.1。前端构建需要 Node.js 22 或更新版本。运行推理无需训练集。

从 [GitHub Release 下载 paper-fast-119-full-ema.tar.gz](https://github.com/Variate123/algorithm_research_frontend/releases/download/a048-xattnmark-paper-fast-119-v1.0.0/paper-fast-119-full-ema.tar.gz)，放到本仓库根目录后，在 Linux 或 WSL 执行：

    python3.10 -m venv .venv
    . .venv/bin/activate
    python -m pip install 'numpy>=1.23,<2'
    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    npm install
    npm test
    npm run build

权重位于 `models/paperfast-119/report/ema.pt`，SHA-256 为 `ad98b945985a17997b935f454487065951656ae8339cad3a8d1bcdea5a3fca6c`。启动时，服务会核对导出信息与校准配置的来源和模型结构，并校验 EMA 文件。 [正式版校准配置](algorithms/group_a048_xattnmark_audio/inference/metadata.json)

## 6. 启动与运行

在仓库根目录执行下列命令。准备脚本会校验 Release、解压推理文件并组装校准配置、结果表和样例。已经组装的模型可以直接用于启动推理。

    . .venv/bin/activate
    python algorithms/group_a048_xattnmark_audio/prepare_local_model.py paper-fast-119-full-ema.tar.gz
    python algorithms/group_a048_xattnmark_audio/inference_service.py --model-dir models/paperfast-119/report --device cpu --port 8787

用另一个终端启动课程页面：

    python3 algorithms/group_a048_xattnmark_audio/gateway.py --dist dist --port 8790 --inference-port 8787

启动成功后，`curl -fsS http://127.0.0.1:8787/healthz` 会返回模型、EMA 摘要和 identity 阈值。纯本地运行可直接打开下方链接。体验华为云上的课程页面时，先建立 SSH 隧道。 [本地目录结构与云端部署说明](docs/group-a048-deployment.md)

1. 打开 [XAttnMark 方法页](http://127.0.0.1:8790/#/methods/group_a048_xattnmark_audio)，也可从「方法集合」进入。
2. 点击「用样例试一试」，选择「写入并回读」，保留消息 2026，点击「开始处理」。
3. 在「处理结果」查看输入和输出的检测分数、阈值、判定及消息回读。需要试听较低强度时，开启「降低水印强度」并重新运行。下载输出 WAV 和 JSON 报告。把下载的 WAV 重新上传，切换到「仅检测」，再次运行，核对回读消息。

课程方法配置使用完整接口地址 `http://127.0.0.1:8790/api/xattnmark/process`。保持推理与 8790 网关运行后，可用 `npm run dev -- --port 5173 --strictPort` 启动 Vite。网关允许 5173 上的本地开发页面请求 API 和下载结果。 [方法配置](public/methods/group_a048_xattnmark_audio.json) · [HTTP 适配](algorithms/group_a048_xattnmark_audio/gateway.py) · [部署与接口说明](docs/group-a048-deployment.md)

## 7. 样例与实际结果

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 5 秒原创合成音 | [input.wav](public/samples/group_a048_xattnmark_audio/input.wav) | [output.wav](public/samples/group_a048_xattnmark_audio/output.wav) · [report.json](public/samples/group_a048_xattnmark_audio/report.json) | mode=embed，message=2026 | 输入未检出，输出检出并读回 2026，16/16 位一致。 |

课程方法页可直接查看输入、输出与水印残差波形、16 位消息对照，以及按编辑切换的检测与归因图表和音质消融表。PaperFast 正式评测的 16 种编辑平均检测准确率为 **96.92%**，平均条件归因为 **94.93%**。变速下检测准确率为 **51.97%**，检测真正率为 **3.93%**。完整模型的 SI-SNR 为 **13.03 dB**，PESQ 为 **2.590**。 [案例与结果分析（含 Figure 6）](docs/group-a048-results.md)

## 8. 验证与已知限制

- `npm test` 通过 7 项，`npm run build` 成功。使用全新解包的 Release 启动本地 CPU 推理后，课程网关页面和 Vite 开发页面均通过写入、WAV 与 JSON 下载、重新上传独立回读测试。5 秒样例在 1.0 倍和 0.5 倍均正确读回 2026，16/16 位一致。离线指标来自正式评测汇总表。
- 云端现场演示要求 ECS 开机并建立 SSH 隧道。停机期间可在 GitHub 查看代码、样例和报告。
- 推理同步返回，长音频等待时间随素材和负载变化。关闭页面或取消等待后，已开始的推理可能继续。任务输出保存在内存中，链接最多有效 15 分钟，容量满时会先清除最早的结果，请及时下载。
- 页面使用固定 identity 阈值直接回读消息。离线条件归因按编辑校准阈值，并使用候选用户池。现场样例与离线指标应分别解读。

## 9. 附加文档

- [部署、访问、HTTP 接口和故障排查](docs/group-a048-deployment.md)
- [案例、复现结果与音质消融](docs/group-a048-results.md)
- [三卡训练源码与复跑所需文件](docs/group-a048-training.md) · [训练包原始 README](training_source_code/README.md)
- [复现项目报告 PDF](assets/group-a048/report.pdf) · [8 张实验图](assets/group-a048/figures/) · [原始结果 CSV](assets/group-a048/data/) · [评测记录与训练审计](assets/group-a048/evidence/)
- [算法接入规范](docs/算法接入规范.md) · [接入自查清单](docs/接入自查清单.md) · [课程提交指南](docs/算法提交指南.md)
