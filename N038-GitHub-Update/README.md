# 第【组号】组 · 基于 SC-SGELU-DCNN 与 BCC 的音频数字水印复现与鲁棒性改进

| 小组信息 | 内容 |
| --- | --- |
| 成员 A | 【A 姓名】（[m-xy-boop](https://github.com/m-xy-boop)）负责主模型搭建、训练、CSVD 选帧、V4/V5 改进与平台接口 |
| 成员 B | 【B 姓名】（【B 的 GitHub 用户名】）负责独立基线、干扰评测、指标统计与跨端复核 |
| 仓库与分支 | [m-xy-boop/algorithm_research_frontend · main](https://github.com/m-xy-boop/algorithm_research_frontend/tree/main) |
| 方法 ID | [n038_audio](public/methods/n038_audio.json) · v1.0.0 |

本项目研究短音频经过变速、低通滤波或 MP3 压缩后，能否完整恢复嵌入的二值水印。同一方法下可切换主模型、基线、消融配置、V4 和 V5。

**快速查看**　[原始音频](public/samples/n038_audio/input.wav) · [主模型报告](public/samples/n038_audio/csvd_select.json) · [V4 变速报告](public/samples/n038_audio/v4.json) · [V5 低通报告](public/samples/n038_audio/v5.json)

## 研究来源与实现

我们参考 Patil、Shelke 和 Hiran（2026）的 [A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security](https://doi.org/10.1007/s11042-026-21865-8)，在 [课程展示平台](https://github.com/lym-lab/algorithm_research_frontend) 上接入自行实现的音频水印方法。论文未披露的实现细节采用组内方案。结果来自本组数据与评测流程。

- **主模型**采用 GFEVO 搜索嵌入位置，按奇异值筛选 32 帧，使用 SC-SGELU-DCNN 接收网络提取编码后的水印。另提供 A48 基线、关闭奇异值选帧和能量引导选位方案。
- **V4** 使用 56 个时隙，在接收端加入变速对齐与纠错。
- **V5** 使用 96 个时隙，将候选频点集中在 375 至 3,812.5 Hz，并配合纠错。V4 与 V5 共用第 20 轮基线网络权重，各自使用配套的位置图。
- **独立对照与复核**涵盖 CNN、DCNN、DBN、DNN 以及 QIM、SSAW、相位编码等基线。B 端代码在 [N038-B-Reproduction](N038-B-Reproduction/README.md)，通过离线脚本评测，不另设前端方法 ID。

平台演示根据随机种子生成 16×16 测试图像，编码为 1,024 位，完成嵌入、可选扰动、提取和恢复比较。实验验证水印恢复能力，未独立验证 BCC 的安全性。

## 代码与文档

| 内容 | 入口 |
| --- | --- |
| 平台注册 | [方法索引](public/methods/index.json) · [方法配置](public/methods/n038_audio.json) · [样例](public/samples/n038_audio/) |
| 主模型 | [算法说明与训练步骤](algorithms/n038_audio/README.md) · [训练](algorithms/n038_audio/e20/train20.py) · [CSVD 选帧](algorithms/n038_audio/e20/csvd20.py) · [GFEVO 选位](algorithms/n038_audio/e20/guided.py) |
| 服务 | [依赖清单](algorithms/n038_audio/requirements.txt) · [权重安装](algorithms/n038_audio/e20/install_weights.py) · [HTTP 接口](algorithms/n038_audio/e20/service.py) · [接口测试](algorithms/n038_audio/e20/test_service.py) |
| V4 与 V5 | [模块说明](N038-V4-V5/N038-V4-V5/README.md) · [V4 源码](N038-V4-V5/N038-V4-V5/e20/codec4.py) · [V5 源码](N038-V4-V5/N038-V4-V5/e20/codec5.py) |
| 实验材料 | [实验指南](N038-V4-V5/N038-V4-V5/docs/experiments.md) · [录音来源](N038-V4-V5/N038-V4-V5/docs/recordings.md) · [合成样例清单](N038-V4-V5/N038-V4-V5/docs/synthetic_manifest.json) |
| 实验数据 | [主模型验证汇总](algorithms/n038_audio/results/summary.csv) · [逐种子记录](algorithms/n038_audio/results/by_seed.csv) · [鲁棒性汇总](N038-V4-V5/N038-V4-V5/results/synth_seed121/summary.csv) · [逐段结果](N038-V4-V5/N038-V4-V5/results/synth_seed121/segments.csv) |
| B 端独立复现 | [源码](N038-B-Reproduction/src/n038b/) · [脚本](N038-B-Reproduction/scripts/) · [测试](N038-B-Reproduction/tests/) · [跨端对照](N038-B-Reproduction/reports/AB_summary.csv) |

## 本地运行

验证环境为 Debian 13、AMD EPYC 9V74 CPU、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、FastAPI 0.141.1、Uvicorn 0.52.1、Node.js 24.24.0、npm 11.21.3。未测定最低内存需求。无需 GPU。测试 MP3 时另需支持 libmp3lame 的 FFmpeg。以下命令均从前端仓库根目录运行。

### 1. 准备模型并启动后端

仅查看已有 WAV 和 JSON 报告无需权重。运行完整推理时，请向小组索取原始模型包 `N038_E20_B_v2.zip`，放到仓库上一级目录。安装脚本校验 40 份权重并写入用户主目录的 `.n038/e20`。请勿把模型包或权重放入 Git 仓库。仅有 V4/V5 的 10 份共享权重时，无法运行完整主模型自检。

```bash
python -m pip install -r algorithms/n038_audio/requirements.txt
python algorithms/n038_audio/e20/install_weights.py ../N038_E20_B_v2.zip
python -B N038-V4-V5/N038-V4-V5/e20/check.py
python -B algorithms/n038_audio/e20/check.py
python -B algorithms/n038_audio/e20/test_service.py
python -B algorithms/n038_audio/e20/service.py
```

服务监听 `http://127.0.0.1:8038/process`，只供本机使用。上面的统一入口从本机模型目录读取权重。独立 V4/V5 脚本与 HTTP 服务共用外部模型目录。如需自定义路径，请让安装及运行过程使用同一环境变量 `N038_MODEL_DIR`，指向包含 `weights/` 的目录。

### 2. 启动前端

保持后端运行，在另一个终端执行以下命令，按终端提示打开本地页面。

```bash
npm install
npm test
npm run build
npm run dev
```

选择“音频水印 · CSVD 选帧与 V4、V5 对照”，加载样例，核对参数后开始处理。试听音频并下载报告，查看错误位数 `errors`、整图恢复标记 `exact_image` 和嵌入前后的 `psnr_db`。

## 接口、参数与输出

接口以 POST 接收 `multipart/form-data`。字段 `method_id` 为 `n038_audio`，`input_file` 为单段非静音的 16 kHz 单声道 PCM16 WAV，大小不超过 1 MiB，时长至少 4 秒且小于 8 秒。`parameters` 为 JSON 字符串。

| 参数 | 默认值 | 可选值 |
| --- | --- | --- |
| `profile` | `csvd_select` | `csvd_select`、`main`、`raw_coefficient_matrix`、`energy_guided`、`v4`、`v5` |
| `seed` | `121` | 121 至 130 的整数，选择测试图像与权重 |
| `condition` | `clean` | `clean` 无扰动、`speed105` 变速、`lowpass4k` 低通、`mp3_64k` 压缩 |

返回带水印音频 `marked.wav`、公开参数 `public.json`、恢复报告 `report.json`。有扰动时另返回 `received.wav`。服务一次处理一段，结果仅保存在内存中，最多保留最近 32 次，15 分钟后过期，重启后清空。

<a id="checks"></a>
## 验证结果与边界

| 检查 | 实测结果 |
| --- | --- |
| 前端 | `npm test` 6 项通过，`npm run build` 成功。使用 Vite 6.4.3 构建，Chromium 141 访问本地生产预览。 |
| 算法 | 40 份 E20 权重通过校验。主模型与对照共 8 个样例、V4/V5 共 4 个离线样例通过，均为 0/1,024 位错误。3 项 FastAPI 测试通过。 |
| 网页 | 从方法集合进入并刷新页面，逐一载入下表样例，提交至本机接口。返回音频与仓库样例逐字节一致。预览可加载，音频、报告、公开参数、参数记录均可下载。 |
| 额外上传 | 另行生成并上传 4.4 秒单声道测试噪声，使用 V5、种子 129 与 64 kbps MP3 压缩，0/1,024 位错误。检查了移除与重选文件、缺少输入和种子越界提示。 |
| B 端 | 在 [B 端目录](N038-B-Reproduction/README.md)使用 PyTorch 2.9.1 CPU 运行 pytest，23 项通过，3 项 A48 集成测试因未提供独立 A48 交接包而跳过。完整 E20 包用于本平台推理。 |

服务可用时间取决于本地后端进程。四个网页用例均为短音频，本机网页从点击到显示结果约需 0.5 至 1.3 秒，耗时受机器与音频条件影响。取消等待后后端仍可能继续处理。网页清空本页会移除当前显示，已下载的文件可自行删除。


固定 [input.wav](public/samples/n038_audio/input.wav) 与种子 121，按下表复核。三个样例使用不同的扰动条件，不能直接据此比较版本优劣。

| 方案 | 扰动 | 样例音频 | 错误位 | 证据 |
| --- | --- | --- | ---: | --- |
| 主模型 | 无扰动 | [带水印音频](public/samples/n038_audio/csvd_select.wav) | 0/1,024 | 浏览器复跑，整图恢复 |
| V4 | 1.05 倍变速 | [接收音频](public/samples/n038_audio/v4.wav) | 0/1,024 | 浏览器复跑，整图恢复 |
| V5 | 4 kHz 低通 | [接收音频](public/samples/n038_audio/v5.wav) | 0/1,024 | 浏览器复跑，整图恢复 |

### 已有实验记录

下述数据来自组内历史评测，本次未重新训练或重跑完整数据集。第 20 轮无扰动验证记录覆盖 344 段音频和 10 个种子。CSVD 选帧方案完整恢复 3,440/3,440 张图像，平均 PSNR 为 54.586 dB。关闭选帧组恢复 3,438/3,440 张，平均 PSNR 为 51.962 dB。两组分别训练，差异不能完全归因于单一模块。

在另一组固定种子 121 的 96 段合成音频中，各条件下完整恢复的图像数如下。

| 版本 | 无扰动 | 1.05 倍变速 | 4 kHz 低通 | 64 kbps MP3 |
| --- | ---: | ---: | ---: | ---: |
| V4 | 96/96 | 96/96 | 0/96 | 32/96 |
| V5 | 96/96 | 87/96 | 96/96 | 96/96 |

本组数据中，V4 在变速条件下完整恢复的样例更多，V5 在低通和 MP3 压缩条件下表现更好。其他音频、种子和扰动强度仍可能产生误码。当前材料仅覆盖部分消融实验。

B 端还保留了早期 A48 与 V4 的独立验证记录，所用冻结模型和数据口径详见 [B 端报告](N038-B-Reproduction/results/a48_exact/REPORT.md) 与 [V4 跨端比较](N038-B-Reproduction/reports/V4_comparison.md)。早期测试录音曾用于开发，不能视作独立盲测。没有开展真人 MOS 听评。

## 附加文档与来源

以下链接覆盖本次仓库内的 Markdown 文档。B 端保留早期研究日志，其中部分历史路径只在原始实验环境中可用。平台源自 [lym-lab](https://github.com/lym-lab/algorithm_research_frontend)，本组自行实现算法，所用第三方依赖遵循各自许可。详见 [B 端来源说明](N038-B-Reproduction/NOTICE.md)。

- `.github`　[PR 模板](.github/pull_request_template.md)

- `仓库根目录`　[贡献指南](CONTRIBUTING.md)

- `N038-B-Reproduction`　[Notice](N038-B-Reproduction/NOTICE.md) · [N038 · 音频水印论文复现（B 角色代码）](N038-B-Reproduction/README.md)

- `N038-B-Reproduction/data`　[数据说明](N038-B-Reproduction/data/README.md)

- `N038-B-Reproduction/docs`　[A48 首次交接记录](N038-B-Reproduction/docs/A48_HANDOFF_REVIEW.md) · [A48 严格输入复现与 B 端验证](N038-B-Reproduction/docs/A48_RESULTS.md) · [听评流程（未开展真人听评）](N038-B-Reproduction/docs/MOS.md) · [原文核对与 B 角色复现边界](N038-B-Reproduction/docs/PAPER_AUDIT.md) · [文档索引](N038-B-Reproduction/docs/README.md) · [N038 论文复现 B 角色](N038-B-Reproduction/docs/README_DEVELOPMENT.md) · [Role B implementation decisions](N038-B-Reproduction/docs/ROLE_B_DECISIONS.md) · [B 角色当前状态](N038-B-Reproduction/docs/STATUS.md)

- `N038-B-Reproduction/external`　[A 角色的 A48 交接包（未随本仓库分发）](N038-B-Reproduction/external/README.md)

- `N038-B-Reproduction/reports`　[B 的跨端复核证据](N038-B-Reproduction/reports/README.md) · [V4 补充验证 · A 与 B 跨环境对照](N038-B-Reproduction/reports/V4_comparison.md)

- `N038-B-Reproduction/results`　[结果快照](N038-B-Reproduction/results/README.md)

- `N038-B-Reproduction/results/a48_exact`　[N038 · 训练预算补充（验证集）](N038-B-Reproduction/results/a48_exact/BUDGET.md) · [N038 · B 端分类指标附录](N038-B-Reproduction/results/a48_exact/CLASSIFICATION.md) · [N038 · B 端实测结果](N038-B-Reproduction/results/a48_exact/REPORT.md) · [N038 · B 端安全对照与不可复现边界](N038-B-Reproduction/results/a48_exact/SECURITY.md)

- `N038-V4-V5/N038-V4-V5`　[N038 · V4 与 V5 音频水印](N038-V4-V5/N038-V4-V5/README.md)

- `N038-V4-V5/N038-V4-V5/docs`　[实验指南](N038-V4-V5/N038-V4-V5/docs/experiments.md) · [外部真实录音来源](N038-V4-V5/N038-V4-V5/docs/recordings.md)

- `algorithms/n038_audio`　[N038 音频水印主模型与平台接口](algorithms/n038_audio/README.md)

- `docs`　[使用说明](docs/使用说明.md) · [课程 README 模板](docs/小组README模板.md) · [接入自查清单](docs/接入自查清单.md) · [算法接入规范](docs/算法接入规范.md) · [算法提交指南](docs/算法提交指南.md)
