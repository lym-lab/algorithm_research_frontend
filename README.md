# A086 · 基于 VQ-VAE 与韵律参数的说话人匿名化

输入一段语音，换掉说话人的音色，尽量保留说话内容、停顿和语调。先对比[原声](public/samples/a086_speaker_anonymization/input.wav)和[匿名结果](public/samples/a086_speaker_anonymization/output.wav)，再按下面的步骤，用同一条语音调用华为云模型。

- 选题：[Exploring VQ-VAE with Prosody Parameters for Speaker Anonymization](https://www.isca-archive.org/spsc_2024/leang24_spsc.html)，Leang 等，SPSC 2024，DOI 10.21437/SPSC.2024-21。
- 第 A086 组：孙鼎（1120241810，[@EXIAXXX](https://github.com/EXIAXXX)）负责实现、训练、调试、评测和部署。谭子聪负责论文调研与资料整理，未提供 GitHub 用户名。
- [小组 Fork](https://github.com/EXIAXXX/algorithm_research_frontend) · [提交分支](https://github.com/EXIAXXX/algorithm_research_frontend/tree/group_A086_a086_submission) · [成果 PR #82](https://github.com/lym-lab/algorithm_research_frontend/pull/82)
- 方法 ID：`a086_speaker_anonymization`。[方法配置](public/methods/a086_speaker_anonymization.json) · [索引](public/methods/index.json) · [接口代码](algorithms/a086_speaker_anonymization/platform_api.py) · [模型源码与版本](https://github.com/EXIAXXX/speech-recognition-course/tree/ddef6bbff3b1477afa9a7e675e5a8bab1a52ad89)

## 答辩材料

[下载项目验收汇报 PPT（增强版 V4，15 页）](https://github.com/EXIAXXX/algorithm_research_frontend/raw/refs/heads/group_A086_a086_submission/docs/A086_defense_v4.pptx) · [仓库内查看文件](docs/A086_defense_v4.pptx)

PPT 第 11 页介绍的是答辩现场使用的 SSH 隧道。通过本平台运行模型时，浏览器直接连接华为云 HTTPS 接口，无需配置隧道。

## 第一次运行（调用已部署的模型）

准备 Git、Node.js 22 和 npm。在终端执行以下命令，不需要安装 Python 或下载权重。

```bash
git clone --branch group_A086_a086_submission --single-branch https://github.com/EXIAXXX/algorithm_research_frontend.git
cd algorithm_research_frontend
npm install
npm run dev
```

打开终端显示的地址，在“方法集合”进入“基于 VQ-VAE 与韵律参数的说话人匿名化”。点“用样例试一试”，保留“随机音高”和种子 42，说话人标签留空，点击“开始处理”。结果出现后可试听和下载 `anonymous.wav`。比较说话人的音色、词语清晰度和停顿，再改用“保留原音高”作对照。输入和静态样例在本分支，在线处理依赖云服务。

[检查云端状态](https://123.249.42.150/health) · [本地安装模型、启动服务和命令行验证](UPLOAD_GUIDE.md) · [推理权重与试听材料](https://github.com/EXIAXXX/speech-recognition-course/releases/tag/a086-course)。健康检查只确认服务响应和主要权重存在，完整验证需要实际处理样音。

## 输入、参数与结果

上传一个 WAV 或 FLAC，0.25–30 秒、最多 25 MiB、8–192 kHz、单声道或双声道。返回一个 16 kHz、16 位、单声道 WAV。接口为 `POST https://123.249.42.150/process`，不是网页地址。

| 参数 | 默认值 | 用法 |
| --- | --- | --- |
| `f0_strategy` | `random` | `original` 保留原音高，`random` 把整句音高乘以 0.8–1.2 的随机系数，`target_mean` 将有声帧平均音高对齐目标均值。三者都替换身份。 |
| `seed` | `42` | 0–2147483647 的整数，控制伪身份抽样及随机音高系数。 |
| `source_speaker` | 留空 | 可选，最多 120 个可打印字符。已知语料 ID 时用于从候选池排除同一 ID，不要填真实姓名。 |

只上传有权处理的非敏感录音。浏览器将文件发送到本组华为云 ECS。服务一次处理一个请求，忙时返回 429。取消等待只中断浏览器请求，已启动的推理仍可能运行，子进程上限 180 秒。处理结束后清理临时输入与元数据。结果缓存在内存，持有链接的人可访问，最多保留 30 分钟、至多 32 条，重启后失效。请及时下载。

## 方法和实验边界

本组根据论文独立实现。VQ-VAE 编码语音内容，双向 GRU 编码基频和能量，ECAPA 提供说话人特征。推理从距离较远的 200 名候选者中随机抽取 100 人，平均其向量形成伪身份，再由条件 HiFi-GAN 合成语音。

训练使用 LibriSpeech train-clean-100 的内部划分，训练侧 201 人、约 80.33 小时，规模小于原论文。加入相位对齐的八谐波基频激励，目标均值策略是近似实现。平台适配器负责参数校验、调用模型、临时文件清理和结果下载。没有复现原论文的全部数据条件，也不主张性能等同。

| 25 人开发集 | 原声 | 随机音高匿名化 |
| --- | ---: | ---: |
| Whisper base.en 词错率 WER ↓ | 2.74% | 25.03% |
| 固定 ECAPA 等错误率 EER ↑ | 0.00% | 16.67% |

固定验证器更难关联原身份，但识别错误增加。低音气泡音、金属感和清晰度损失仍可能出现。该实验不保证抵御其他识别器，也不保证任意上传的语音都能匿名。更多细节见[课程报告](https://github.com/EXIAXXX/speech-recognition-course/blob/ddef6bbff3b1477afa9a7e675e5a8bab1a52ad89/docs/delivery/report.md)和[配对评测记录](https://github.com/EXIAXXX/speech-recognition-course/tree/ddef6bbff3b1477afa9a7e675e5a8bab1a52ad89/docs/delivery/results)。

## 接入验证与来源

2026-12-31 在本分支的平台前端与 Ubuntu 22.04 云端 CPU 上联调。6.96 秒 WAV 经公网处理约 8.4 秒，浏览器预览、下载成功，结果与直接请求的文件逐字节一致。另上传 4 秒 FLAC，目标平均音高、种子 77，约 5.7 秒完成。耗时随机器和网络变化。平台检查命令为 `npm test` 和 `npm run build`。

样例来自 Panayotov 等的 [LibriSpeech / OpenSLR 12](https://www.openslr.org/12/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。输入经过重采样和去直流，输出由本组模型生成。说话人编码器来自 [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)，模型与第三方代码遵循各自上游许可。平台源自 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)。
