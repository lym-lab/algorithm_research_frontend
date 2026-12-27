# A081：情感保持的语音匿名化

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 课程未分组；个人组，以论文选题编号 **A081** 作为提交标识 |
| 选题名称 | 情感保持的语音匿名化 |
| 成员 | 个人组，GitHub 用户名 [jie671](https://github.com/jie671)，独立完成论文复现、算法实现、平台接入与测试 |
| 方法 ID | `emotional_speech_anonymization` |
| 本组仓库与提交分支 | <https://github.com/jie671/algorithm_research_frontend>，分支 `a081_submission` |

本方法解决"隐藏说话人身份但保留情感表达"的问题：输入一段单人中文语音，输出由随机种子决定的伪说话人语音，音色与原说话人无关，同时尽量保留原句的情绪类别、音高起伏、语速、停顿与轻重音。适用于语音隐私保护场景（如语音助手数据脱敏、公开语料发布前的说话人匿名化），属于主动防御方向。

## 2. 论文与代码来源

- 论文：*Emotional Speech Anonymization: Preserving Emotion Characteristics in Pseudo-speaker Speech Generation*（VPC 2024，作者 Anemone 等）。论文提出 wav2vec/GST 两条情感编码路线、Yaapt F0 编码、HiFiGAN 声码器与多 VC 权重融合，在 VPC2024 上将说话人验证 EER 从 17.60% 提升到 31.55%，情感识别率保持 49.96%（原始 70.07%）。
- 本组实现为**工程化复现**：未直接使用论文闭源模型，改用开源组件搭建同构流水线——Whisper（ASR）+ ChatTTS（伪说话人生成）+ 信号处理韵律迁移（语速/音高/能量）+ emotion2vec（情绪评估）。取舍对照详见[项目报告](docs/项目报告.docx)第二章。
- 使用的开源项目：[ChatTTS](https://github.com/2noise/ChatTTS)（v0.2.5）、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)（1.2.1，模型 small）、[FunASR / emotion2vec](https://github.com/modelscope/FunASR)（1.4.30，模型 `iic/emotion2vec_base_finetuned`）、[librosa](https://github.com/librosa/librosa)、[Parselmouth](https://github.com/YannickJadoul/Parselmouth)。
- 本组算法代码位置：[algorithms/emotional_speech_anonymization/](algorithms/emotional_speech_anonymization/README.md)。
- 第三方许可证与引用：ChatTTS 权重遵循其官方许可（代码 AGPL-3.0，权重 CC BY-NC 4.0，仅限非商业研究用途）；emotion2vec 模型遵循 ModelScope 页面许可；本仓库不随库分发任何模型权重。测试数据使用 [ESD 情感语音数据集](https://github.com/HLTSingapore/Emotional-Speech-Data)（仅限研究用途，未随库分发）。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| ASR 转写（faster-whisper small，中文） | 已完成 | `emotional_voice_anonymizer.py` `transcribe_audio()`；500 条 ESD 测试全部转写成功 |
| ChatTTS 伪说话人生成（种子控制音色） | 已完成 | 同上 `synthesize()`；固定种子可复现同一音色 |
| 语速/停顿迁移（按字对齐 + 停顿位置精修） | 已完成 | 同上 `transfer_rate()`；时长误差 1.4–4.2%（500 条实测） |
| 音高轮廓迁移（Parselmouth 半音域重塑） | 已完成 | 同上 `transfer_pitch()`；音高起伏保留比 0.96–0.98 |
| 能量包络迁移（±6 dB 限幅） | 已完成 | 同上 `transfer_energy()`；修复轻音字与音量突变 |
| emotion2vec 情绪评估 + 规则法后备 | 已完成 | 同上 `estimate_emotion_model()` / `estimate_emotion()`；ESD 源标签判对率 100% |
| 平台 HTTP 接入（FastAPI，规范 multipart 协议） | 已完成 | `server.py`；本地实测见第 8 节 |
| Gradio 独立界面（离线使用入口） | 已完成 | `python emotional_voice_anonymizer.py` |
| 论文原版 wav2vec/GST 情感编码器与 HiFiGAN | 未复现 | 以 ChatTTS + 韵律迁移替代，差异与影响见项目报告 2.2/4.1 |

相对 baseline 的主要修改：断句位置按原音频停顿精修（避免在"东西"前或"你"后错误切分）、逗号边界裁剪防止字音粘连、轻音字能量下限保护、音高怪音修复、默认强度调优（pitch 1.0 / rate 0.9 / energy 0.9）、接入 emotion2vec 替代纯规则情绪判断。

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `source_audio` | 音频 WAV/MP3/FLAC/OGG/M4A | 是 | ≤50 MB；建议 3–15 秒单人中文语音；MP3/M4A 需本机安装 ffmpeg |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `reference_emotion` | select | 平静（平静/开心/悲伤/生气） | 源音频情绪标签，用于报告对照 |
| `transcript` | text | 空（≤500 字符） | 留空自动 ASR；填写可避免识别误差 |
| `seed` | integer | 42（0–2147483647） | 伪说话人音色种子 |
| `pitch_strength` | number | 1.0（0–1，步长 0.1） | 音高轮廓迁移强度 |
| `rate_strength` | number | 0.9（0–1，步长 0.1） | 语速/停顿迁移强度 |
| `energy_strength` | number | 0.9（0–1，步长 0.1） | 轻重音包络迁移强度 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名化语音 | WAV | 伪说话人语音，保留原句韵律与情绪 |
| 处理报告 | JSON | 识别文本、前后音高/能量/时长统计、emotion2vec 情绪对比与分布距离 |

## 5. 环境与安装

- 已验证环境：Windows 11，Python 3.10，CPU 推理（无需 GPU）；内存建议 ≥8 GB（模型加载峰值约 4 GB）。
- 依赖文件：[algorithms/emotional_speech_anonymization/requirements.txt](algorithms/emotional_speech_anonymization/requirements.txt)（含实测版本号）。
- 权重下载（不随仓库分发，共约 2.5 GB）：
  - ChatTTS：从 [HuggingFace 2Noise/ChatTTS](https://huggingface.co/2Noise/ChatTTS) 或 [ModelScope](https://modelscope.cn/models/AI-ModelScope/ChatTTS) 下载完整快照，放到 `algorithms/emotional_speech_anonymization/ChatTTS/`（含 `asset/`、`config/`、`configuration.json`）。
  - faster-whisper small 与 emotion2vec：首次运行自动下载到本机缓存；国内网络可设 `HF_ENDPOINT=https://hf-mirror.com`。

```bash
cd algorithms/emotional_speech_anonymization
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch torchaudio          # 按 pytorch.org 选择平台版本
pip install -r requirements.txt
```

前端另需 Node.js 22+（已验证 v26.15.1 / npm 11.21.3）。

## 6. 启动与运行

1. 启动算法服务（首次请求加载模型约 1–2 分钟）：

   ```bash
   cd algorithms/emotional_speech_anonymization
   python server.py                  # http://127.0.0.1:8000
   ```

   方法配置中的接口地址为 `http://127.0.0.1:8000/process`，换端口时同步修改
   [public/methods/emotional_speech_anonymization.json](public/methods/emotional_speech_anonymization.json) 的 `adapter.endpoint`。

2. 启动前端：

   ```bash
   npm install
   npm run dev
   ```

   打开终端打印的地址，在"方法集合"中找到"情感保持语音匿名化"（路径 `#/methods/emotional_speech_anonymization`）。

3. 第一次运行：使用方法详情页自带样例（合成语音"我说过几次了不要动我的东西，你怎么就是不听"），点击"用样例试一试"自动载入素材与参数（生气 / seed 42 / 1.0 / 0.9 / 0.9），再点击"开始处理"。首次请求加载模型约 1–2 分钟；模型就绪后实测单条 12.6 秒（CPU）。

4. 结果在页面内试听/下载；服务端文件位于 `algorithms/emotional_speech_anonymization/anonymizer_outputs/<时间戳>/`（`anonymized.wav` + `report.json`），该目录已被 .gitignore 排除，可整目录删除清理。

离线入口（不经前端）：`python emotional_voice_anonymizer.py` 启动 Gradio 界面；或按 [算法目录 README](algorithms/emotional_speech_anonymization/README.md) 中的 curl 命令直接调接口。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 生气语气匿名化（合成音演示） | [source_synthetic.wav](public/samples/emotional_speech_anonymization/source_synthetic.wav) | [anonymized_synthetic.wav](public/samples/emotional_speech_anonymization/anonymized_synthetic.wav) | 生气 / seed 42 / pitch 1.0 / rate 0.9 / energy 0.9 | 音色完全更换；逗号处停顿保留；愤怒的重音与语调起伏保留 |

对应处理报告：[report_synthetic.json](public/samples/emotional_speech_anonymization/report_synthetic.json)。样例输入为 ChatTTS 合成语音，不含任何真人录音。

批量测试（ESD 中文子集，每类情绪 100 条、共 500 条，全部处理成功）：

| 情绪 | 源标签判对率 | 匿名化后情绪保持率 | 音高起伏保留比 | 平均时长误差 |
| --- | --- | --- | --- | --- |
| neutral | 100% | 55% | 0.97 | 2.74% |
| happy | 100% | 23% | 0.96 | 1.95% |
| angry | 100% | 25% | 0.96 | 1.40% |
| sad | 100% | 63% | 0.98 | 4.17% |
| surprise | 100% | 17% | 0.98 | 3.04% |

总体保持率 36.6%（183/500）。surprise 偏低部分源于评估口径：emotion2vec 四类映射不含"惊讶"。完整实验设计与分析见[项目报告](docs/项目报告.docx)。

## 8. 验证与已知限制

- 已执行：500 条 ESD 中文批量测试（零失败）；`npm test`（6/6 通过）与 `npm run build` 通过；本地起服务后按平台 multipart 协议实测完整处理，并在前端页面用样例完成一次端到端运行（12.6 秒，结果可试听/下载）；参数非法（情绪标签、种子、格式、JSON）均返回明确错误信息；强度置 0 时对应迁移正确关闭。
- 接口状态：本地服务，需按第 6 节自行启动；无公网常驻部署。
- 已知限制：
  - 情绪保持率与论文 SER 49.96% 尚有差距，瓶颈在 ChatTTS 中性嗓音质感对情绪音色的稀释（详见报告 4.1）；
  - 仅支持中文；惊讶/恐惧等超出四类标签的情绪评估口径受限；
  - 未做说话人验证 EER 的对抗测试，匿名强度未量化验证；
  - CPU 单条 30–60 秒，无异步取消协议，处理中请勿重复提交。

## 9. 附加文档

- [项目报告（论文背景、方法对照、实验与分析）](docs/项目报告.docx)
- [算法代码与运行说明](algorithms/emotional_speech_anonymization/README.md)
- [平台原始 README（保留）](docs/平台原始README.md)
- [算法提交指南](docs/算法提交指南.md) ｜ [算法接入规范](docs/算法接入规范.md) ｜ [接入自查清单](docs/接入自查清单.md)
