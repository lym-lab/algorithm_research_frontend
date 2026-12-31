# 第lcxzhy组：Deep Learning-based F0 Synthesis for Speaker Anonymization

> 本文件是本组提交分支的根目录 README，替换了平台原始说明。平台原始文档见 [docs/](docs/)。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第lcxzhy组 |
| 选题名称 | Deep Learning-based F0 Synthesis for Speaker Anonymization |
| 成员 | 刘晨曦（@0jessica3）、张涵煜（@zhanghanyu2026）。分工：刘晨曦负责论文研读、背景与方法梳理，完成复现环境搭建、数据准备及 F0 回归器的实现、训练与调参；张涵煜负责评测方案设计、同目标 A/B 对照与预测端诊断实验，完成结果归因分析、反证实验，并承担报告统稿、图表与参考文献整理。 |
| 方法 ID | `group_lcxzhy_f0_anonymization`、`t8_speaker_anonymization` |
| 本组仓库与提交分支 | `https://github.com/0jessica3/algorithm_research_frontend`，分支 `group_lcxzhy_submission`；PR 标题用 `第lcxzhy组-Deep Learning-based F0 Synthesis for Speaker Anonymization` |

两个方法做的是同一件事：把一段语音里的说话人身份换掉，同时尽量保住内容和时长。输入都是一段 WAV / FLAC 语音（单个文件，≤25 MB，0.5–180 秒），输出是匿名化后的 16 kHz 单声道 WAV 和一份 JSON 报告。两个方法挂在同一个算法服务后面，接口分别是 `POST /process` 和 `POST /process_t8`，前端里各占一张方法卡片。

F0 方法冻结了 VPC 2024 B6 的全部组件，只训练一个约 14.8 万参数的逐帧 F0 回归器 FrameF0；T8 方法按 HLTCOE/JHU 的 VPC 2024 提交复现了 6 条系统（kNN-VC、Whisper-VITS、Admixture p=0.4 和自训的三个 WavLMConv）。

## 2. 论文与代码来源

- 论文一：Unal Ege Gaznepoglu, Nils Peters, *Deep Learning-based F0 Synthesis for Speaker Anonymization*, arXiv:2306.16860v1（VPC 2022）。
- 论文二：*HLTCOE JHU Submission to the VoicePrivacy Challenge 2024*（VPC 2024 T8 赛道）。
- baseline：VPC 2024 B6 基线组件，来自 Speech-Aware-Toolkit（SA-toolkit）的 `bn_tdnnf_600h_vq_64` ASR-BN 与 `hifigan_bn_tdnnf_600h_vq_48_v1` HiFi-GAN 声码器；B6 本身是 VPC 2024 官方基线。
- 本组算法代码：`algorithms/group_lcxzhy_f0_anonymization/`（F0）与 `algorithms/t8_speaker_anonymization/`（T8），服务平台 `algorithms/server/`。
- 第三方代码与许可证：
  - kNN-VC 官方代码（`third_party/knn-vc/`），原仓库 LICENSE 随代码保留；
  - SpeechBrain（ECAPA-TDNN 说话人嵌入）、Piper（LibriTTS VITS 音色）、faster-whisper（Whisper medium.en）、WavLM-Large 均按各自原许可使用，权重不进仓库；
  - SA-toolkit 为其原仓库发布，本组只作推理调用。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| F0 回归器 FrameF0 的训练与推理（输入为 B6 ASR-BN 的 VQ 前 256 维 + 目标说话人 247 维 one-hot） | 已完成 | `algorithms/group_lcxzhy_f0_anonymization/f0anon/`；`run_demo.py` 跑 4 条样例；验证集 VDA 93.09% / GPE 23.81% / FPE 19.65% |
| F0 方法接入平台接口 `/process` | 已完成 | `algorithms/server/server_app.py::handle_process`；`public/methods/group_lcxzhy_f0_anonymization.json` |
| T8 六条推理链路（kNN-VC、Whisper-VITS、Admixture p=0.4、WavLMConv base / +Adv / +Adv+Disc） | 已完成 | `algorithms/t8_speaker_anonymization/engine.py`、`conv_model.py`、`third_party/knn-vc/` |
| T8 自训 WavLMConv 三个权重（目标说话人 #145 + FastSpeech2 风格解码器） | 已完成 | 权重 `models/conv/conv_{base,adv,adv_disc}.pt`（不进仓库，见 [docs/weights.md](docs/weights.md)） |
| T8 方法接入平台接口 `/process_t8` | 已完成 | `algorithms/server/server_app.py::handle_process_t8`；`public/methods/t8_speaker_anonymization.json` |
| 两个方法共用一套算法服务，前端同页面可选 | 已完成 | `algorithms/server/run_server.py` 启动；`npm run dev` 后首页方法集合出现两张卡片 |
| 在云主机（2 vCPU / 5.6 GB / 无 GPU）上部署运行 | 已完成（F0 已验证，T8 待云端复核） | `POST /process` 返回 200，`/files/` 可取回 wav 与报告；T8 只完成接口挂载，见第 8 节 |

## 4. 输入、输出与参数

### 输入字段（两个方法相同）

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，`audio/wav`、`audio/x-wav`、`audio/flac`、`audio/x-flac` | 是 | 配置上限 25 MB；服务端转 16 kHz 单声道，时长 0.5–180 秒，超限返回 400 |

### 额外参数

| 方法 | 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- | --- |
| F0 | `seed` | integer | 默认 42，0–2147483647 | 决定从 SA HiFi-GAN 的 247 人池里选哪位匿名目标说话人 |
| F0 | `pitch_strength` | number | 默认 1.0，可填 0.5–1.0，步长 0.05 | 1.0 为完全使用回归器预测的 F0；小于 1.0 时预测 F0 与源语音原始 F0 在对数域混合 |
| T8 | `system` | select | 默认 `admix`；可选 `knn`、`tts`、`conv_base`、`conv_adv`、`conv_adv_disc` | 选匿名化系统：Admixture、kNN-VC、Whisper-VITS 或三个 WavLMConv 权重 |
| T8 | `seed` | integer | 默认 42，0–2147483647 | 控制目标说话人、VITS 音色或 Admixture 分支（seed 随机数 <0.4 走 Whisper-VITS，否则 kNN-VC） |

### 输出

| 方法 | 输出 | 文件类型 | 含义 |
| --- | --- | --- | --- |
| F0 | 匿名化语音 + 报告 | WAV + JSON | 语音：16 kHz PCM_16；报告：源/预测/输出 F0 中位值、清浊音一致率、目标说话人池下标与名字、源/匿名说话人余弦相似度 |
| T8 | 匿名化语音 + 报告 | WAV + JSON | 语音：16 kHz PCM_16，统一 −16 dB 响度归一化；报告：所用系统、分支或目标池下标、时长、转写文本（Whisper-VITS 分支）、音色编号等 |

## 5. 环境与安装

- 已验证环境一：Windows 11 + conda Python 3.10，RTX 5070 Ti（GPU 推理；F0 训练与 T8 评测在这台上跑）。
- 已验证环境二：Huawei Cloud EulerOS 3.0（内核 6.6），Python 3.11.6，2 vCPU / 5.6 GB 内存 / 4 GB swap，无 GPU，CPU 推理（部署机）。
- 依赖文件：`algorithms/group_lcxzhy_f0_anonymization/requirements.txt`（同时包含 T8 需要的 `faster-whisper==1.2.1`、`piper-tts==1.9.2`）、`constraints.txt`（torch / torchaudio 固定 2.6.0）、Linux 自动装环境脚本 `setup_env.sh`。
- torch / torchaudio 要按机器单独装且版本配对：CPU 用 `--index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/`，GPU 用 `--index-url https://download.pytorch.org/whl/cu124`。
- 权重大小与来源见 [docs/weights.md](docs/weights.md)：F0 约 270 MB，T8 约 4.4 GB（WavLM-Large 1.2 GB、Whisper medium.en 1.5 GB、参考特征 781 MB、自训 WavLMConv 831 MB 等）。权重不进仓库，仓库里只留 [algorithms/group_lcxzhy_f0_anonymization/WEIGHTS.md](algorithms/group_lcxzhy_f0_anonymization/WEIGHTS.md) 与 [algorithms/t8_speaker_anonymization/WEIGHTS.md](algorithms/t8_speaker_anonymization/WEIGHTS.md) 两份目录占位说明；本组自训权重与参考特征走网盘（链接见 docs/weights.md），其余第三方权重从原出处下载，放好后对照 sha256 校验。

安装步骤：

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/
pip install -r algorithms/group_lcxzhy_f0_anonymization/requirements.txt
```

Linux 上也可以一行：`bash algorithms/group_lcxzhy_f0_anonymization/setup_env.sh`（建 `.venv`、装依赖、自检）。内存 4 GB 以下会提示加 swap，实测 F0 推理峰值约 1.4 GB。

## 6. 启动与运行

1. 起算法服务（终端 1）：
   ```bash
   python algorithms/server/run_server.py            # 默认 127.0.0.1:8765，被占用会顺延
   curl http://127.0.0.1:8765/health                 # 看到两个方法 ID 即正常
   ```
   两份方法配置里的 `adapter.endpoint` 已写成 `http://127.0.0.1:8765/process` 与 `.../process_t8`，和默认端口对应。换端口时改这两处，或走服务端 `/methods/<id>.json` 动态改写。
2. 起前端（终端 2，仓库根目录）：
   ```bash
   npm install
   npm run dev
   ```
   浏览器打开终端里打印的地址，首页方法集合里能看到「F0 合成说话人匿名化」和「T8 语音匿名化（HLTCOE/JHU）」两张卡片。
3. 第一次运行：
   - F0：进方法页，直接点「用样例试一试」载入样例 1，`seed=42`、`pitch_strength=1.0`，运行。预期约 5–20 秒（GPU 数秒，CPU 慢一些），返回「匿名化语音 + JSON 报告」两个产物。
   - T8：进 T8 方法页，载入样例 1，`system=admix`、`seed=42`，运行。seed=42 时走 kNN-VC 分支，首次请求要把 WavLM 等模型读进内存，GPU 约 5 秒，CPU 明显更慢。
4. 结果写到哪里：`algorithms/server/server_outputs/`（`anonymized_*.wav` / `report_*.json`、`t8_anonymized_*.wav` / `t8_report_*.json`），页面上的预览和下载通过 `GET /files/<文件名>` 取；上传临时文件也在这个目录，用完即删。结果文件不自动清理，定期手工清空该目录即可。
5. 命令行裸跑 F0（不起前端和服务）：
   ```bash
   cd algorithms/group_lcxzhy_f0_anonymization
   python run_demo.py                 # 4 条样例 → outputs/
   python run_demo.py --cpu --input /path/to/your.wav
   ```

算法配置：[public/methods/group_lcxzhy_f0_anonymization.json](public/methods/group_lcxzhy_f0_anonymization.json)、[public/methods/t8_speaker_anonymization.json](public/methods/t8_speaker_anonymization.json)，索引 [public/methods/index.json](public/methods/index.json) 已追加两个文件名并保留平台原有的两条。

## 7. 样例与实际结果

F0（输入来自 LibriSpeech test-clean，输出由本方法实际运行产生；数据在 `public/samples/group_lcxzhy_f0_anonymization/`）：

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 1 女声 6.98 s | [input_1.wav](public/samples/group_lcxzhy_f0_anonymization/input_1.wav) | [output_1.wav](public/samples/group_lcxzhy_f0_anonymization/output_1.wav) | seed=42, pitch_strength=1.0 | 源 F0 中位 171.6 → 输出 205.1 Hz，回归器预测 191.7 Hz；清浊一致 84.5%；源/匿名余弦 0.017 |
| 2 女声 7.54 s | [input_2.wav](public/samples/group_lcxzhy_f0_anonymization/input_2.wav) | [output_2.wav](public/samples/group_lcxzhy_f0_anonymization/output_2.wav) | seed=43, pitch_strength=1.0 | 202.9 → 164.9 Hz，预测 150.4 Hz；清浊一致 84.6%；余弦 0.135 |
| 3 男声 7.51 s | [input_3.wav](public/samples/group_lcxzhy_f0_anonymization/input_3.wav) | [output_3.wav](public/samples/group_lcxzhy_f0_anonymization/output_3.wav) | seed=44, pitch_strength=1.0 | 118.8 → 176.8 Hz，预测 146.6 Hz；清浊一致 81.2%；余弦 0.035 |
| 4 男声 8.23 s | [input_4.wav](public/samples/group_lcxzhy_f0_anonymization/input_4.wav) | [output_4.wav](public/samples/group_lcxzhy_f0_anonymization/output_4.wav) | seed=45, pitch_strength=1.0 | 126.0 → 183.9 Hz，预测 149.3 Hz；清浊一致 85.0%；余弦 0.060 |

逐条指标与模型总览见 [metrics.json](public/samples/group_lcxzhy_f0_anonymization/metrics.json)。

T8（同样 4 条输入，输出在 `public/samples/t8_speaker_anonymization/`，默认 `system=admix`）：

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 1 女声 6.98 s | [input_1.wav](public/samples/t8_speaker_anonymization/input_1.wav) | [output_1.wav](public/samples/t8_speaker_anonymization/output_1.wav) | system=admix, seed=42 | seed 随机数 ≥0.4，走 kNN-VC 分支，目标说话人池 #21；输出 6.96 s |
| 2 女声 7.54 s | [input_2.wav](public/samples/t8_speaker_anonymization/input_2.wav) | [output_2.wav](public/samples/t8_speaker_anonymization/output_2.wav) | system=admix, seed=43 | kNN-VC 分支，目标池 #124；输出 7.52 s |
| 3 男声 7.51 s | [input_3.wav](public/samples/t8_speaker_anonymization/input_3.wav) | [output_3.wav](public/samples/t8_speaker_anonymization/output_3.wav) | system=admix, seed=44 | seed 随机数 <0.4，走 Whisper-VITS 分支，转写后音色 #602；输出 5.51 s |
| 4 男声 8.23 s | [input_4.wav](public/samples/t8_speaker_anonymization/input_4.wav) | [output_4.wav](public/samples/t8_speaker_anonymization/output_4.wav) | system=admix, seed=45 | kNN-VC 分支，目标池 #228；输出 8.22 s |

逐条指标见 [metrics.json](public/samples/t8_speaker_anonymization/metrics.json)。

## 8. 验证与已知限制

实际跑过的验证：

- F0 验证集（LibriTTS train-clean-100 闭集，1,823 句）：VDA 93.09% / GPE 23.81% / FPE 19.65% / MAE 23.20 Hz / logr 0.808。
- F0 在 VPC 2024 官方评测件 libri_test（1,496 句 / 35,042 词）上：ASR WER 6.87%（2,407 错词），asv_orig EER 44.59%（F 43.07 / M 46.10）。同目标 A/B：B6 原生源 F0 为 EER 44.90% / WER 7.04%，本方法 44.59% / 6.87%。
- T8 在 libri-test 1,496 句上（lazy asv_orig EER）：Whisper-VITS 3.767% / 50.82%，kNN-VC 4.443% / 45.94%，Admixture 4.121% / 48.71%，WavLMConv base 3.285% / 38.71%，+Adv 3.650% / 43.22%，+Adv+Disc 4.015% / 41.64%。
- 接口：在云主机上 `POST /process` 实际返回过 200，`/files/` 能取回产物；`/health` 返回两个方法 ID；`GET /methods/<id>.json` 返回改写后的 endpoint。
- 前端侧检查（2026-12-31，Node 22）：在仓库根目录跑 `npm test`，6 项全通过；`npm run build` 构建通过；用平台自带的 `src/lib/contract.js` 逐条校验 `public/methods/index.json` 里 4 份配置（含本组两份），全部通过，默认参数无报错；两份配置引用的 16 个样例文件均存在。
- 服务侧检查（2026-12-31，按本仓库目录结构起 `run_server.py`）：`/health` 返回两个方法 ID，`/methods/t8_speaker_anonymization.json` 的 endpoint 被改写为当前端口，`/samples/...` 可取到样例音频；F0 权重已按 [docs/weights.md](docs/weights.md) 放好，整链路推理需装有 torch 的环境。

已知限制：

- F0 的验证指标是闭集同说话人留出（247 人内），论文表 V 是开放集，不能直接对比；FPE 用的是更严的 `|err| > 0.2·f0_true/√0.8` 阈值，不是论文式(2)的定义。
- EER 都是简化半知情口径（官方 `asv_orig` 直接打分，未在匿名化数据上重训 `ASV_eval_anon`），接近 50% 上限，不能与官方榜直接比。
- F0 方法里 FrameF0 的独立增益有限（WER −0.17pp、EER −0.31pp），原因是冻结的 B6 声码器在入口对 F0 做逐句均值方差归一化，把目标绝对音高抹平了；预测端本身与目标 F0 相关 0.967、方向一致率 100%。本组做过改写 `f0_norm`、归一化域目标、CMVN 辅助损失三种尝试，净收益都为负或为零，成品未采用。
- T8 的目标说话人与分支在论文里按 utt id 的 md5 抽，平台上传没有 utt id，改用 `seed` 代替；参考池是 LibriTTS 245 人（每人约 40 秒），不是论文的 VoxCeleb 5 分钟级；EER 是 lazy 口径。
- 资源与耗时：F0 推理峰值内存约 1.4 GB，单条 5 秒音频 CPU 约 20 秒；T8 权重大（约 4.4 GB），5.6 GB 内存的云主机上未完成全量 CPU 实测，建议有 GPU 的机器或内存 ≥8 GB。请求是同步等待的，前端取消等待会断开请求，但服务端不会中止已在进行的计算，结果文件仍会写进 `server_outputs/`。
- 运行时产物不自动清理；需要时手工清空 `algorithms/server/server_outputs/`。

## 9. 附加文档

- [算法代码与环境总览](algorithms/README.md)
- [F0 推理包说明（链路、样例、训练与限制）](algorithms/group_lcxzhy_f0_anonymization/README.md)
- [T8 推理引擎说明（六条链路与差异）](algorithms/t8_speaker_anonymization/README.md)
- [算法服务接口说明（/process、/process_t8、/files）](docs/service_api.md)
- [权重清单与放置位置（含网盘与校验值）](docs/weights.md)；逐文件对照表：[weights_manifest.csv](docs/weights_manifest.csv)；T8 逐文件校验：[t8_weights_sha256.txt](docs/t8_weights_sha256.txt)
- 权重目录占位说明：[F0](algorithms/group_lcxzhy_f0_anonymization/WEIGHTS.md)、[T8](algorithms/t8_speaker_anonymization/WEIGHTS.md)
- 平台原始文档：[使用说明](docs/使用说明.md)、[算法接入规范](docs/算法接入规范.md)、[算法提交指南](docs/算法提交指南.md)、[接入自查清单](docs/接入自查清单.md)、[小组 README 模板](docs/小组README模板.md)
