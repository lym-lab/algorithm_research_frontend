# 第A107组 · UniAP 语音隐私保护与识别效果评估

本项目复现 UniAP 的数字域实验。对同一句英文录音，先用 DeepSpeech 0.9.3 转写，再加入预先训练好的通用扰动，观察转写中出现的插词、漏词与替换。课程平台可以试听两段音频，并下载识别文本和评估指标。

选题 A107 对应论文 [UniAP: Protecting Speech Privacy With Non-Targeted Universal Adversarial Perturbations](https://doi.org/10.1109/TDSC.2023.3242292)（IEEE TDSC，2024）。方法 ID 为 `uniap`，本组仓库为 [alexy-dot/algorithm_research_frontend](https://github.com/alexy-dot/algorithm_research_frontend)，提交分支为 [uniap_submission](https://github.com/alexy-dot/algorithm_research_frontend/tree/uniap_submission)。

| 成员 | GitHub 用户名 | 分工 |
| --- | --- | --- |
| 高思阳 | [alexy-dot](https://github.com/alexy-dot) | 开发“UniAP 实测”演示网页，实现语音上传、扰动前后试听和识别结果对比。训练并评估标准配置（种子 0、2）和无静音前缀配置（种子 0、1、2），完成全长扰动的前 3 轮训练，主导汇报 PPT 的制作并撰写项目报告。 |
| 汤天意 | 未提供 | 训练并评估标准配置（种子 1）和无随机移位配置（种子 0、1、2），接手完成全长扰动的训练与评估，负责华为云部署，参与汇报 PPT 部分内容的撰写。 |

![课程统一前端的实际处理结果](public/samples/uniap/preview.png)

## 快速运行

### 1. 获取代码和权重

下载并解压[本组提交分支源码](https://github.com/alexy-dot/algorithm_research_frontend/archive/refs/heads/uniap_submission.zip)，进入含有 `package.json` 的仓库根目录。以下命令均从这个目录运行。使用 Node.js 22 和 Python 3.12。统一前端调用本机 CPU 推理服务，首次使用只需下载一次权重，无需训练语料或 GPU。

**下载权重包** [UniAP-weights-v1.zip](https://github.com/alexy-dot/algorithm_research_frontend/releases/download/uniap-weights-v1/UniAP-weights-v1.zip)（约 178 MiB，免登录）。如直接下载受限，可打开[权重发布页](https://github.com/alexy-dot/algorithm_research_frontend/releases/tag/uniap-weights-v1)，在 Assets 中选择同名 ZIP，勿选 Source code。将 ZIP 原样放在仓库根目录，与 `package.json` 同级。安装脚本先核对 SHA-256，再将 DeepSpeech 和 10 个检查点解压到 [算法目录](algorithms/uniap/)，保留已有的同版本文件。

```text
568adce035001f83ce00521b0c02778a486002f2f4497db3320c2013212b9070
```

### 2. 安装并启动算法服务

在终端 A 执行以下命令。macOS 使用系统中已安装的 Python 3.12，Linux 请先确认该解释器支持 venv。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0
python -m pip install -r algorithms/uniap/requirements.txt
python algorithms/uniap/install_weights.py UniAP-weights-v1.zip
python -m uvicorn api:app --app-dir algorithms/uniap --host 127.0.0.1 --port 8765
```

Linux x86_64 只用 CPU 时，建议将安装 torch 的一行换为 `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`。Windows PowerShell 用户用 `py -3.12 -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1` 替换前两行。下方验证记录对应 macOS。

保持终端 A 运行。打开 [接口状态](http://127.0.0.1:8765/health)，应看到 `ready: true` 与 10 个配置。此处仅检查文件是否到位，下一步会实际加载模型。

### 3. 运行统一前端

在仓库根目录另开终端 B，依次执行

```bash
npm install
node algorithms/uniap/check.mjs
npm run dev -- --port 5173 --strictPort
```

自检会上传内置录音，调用默认配置并下载三个结果。看到 `Base · seed 0` 和指标后，打开 [UniAP 方法页](http://127.0.0.1:5173/#/methods/uniap)，也可以在首页搜索 UniAP。点击“用样例试一试”自动填入录音、实验配置及参考文本，再点击“开始处理”。在结果区试听语音，点击每项下方的“下载结果”保存文件。“下载参数记录”可保存本次设置。

## 样例与参数

| 样例文件 | 观察内容 |
| --- | --- |
| [原始录音](public/samples/uniap/input.wav) | LibriSpeech dev-clean 中的 1272-128104-0000，时长 5.855 秒 |
| [基线语音](public/samples/uniap/clean.wav) | 标准配置为原声补上 0.5 秒前置静音，与处理后的录音等长 |
| [扰动后语音](public/samples/uniap/protected.wav) | 相同录音叠加通用扰动，两个输出都是 16 kHz 浮点 WAV |
| [识别与评分报告](public/samples/uniap/report.json) | 包括参考文本、两次识别结果、信噪比、错误率及偏移量 |

默认配置下，识别结果开头从 “mister cuilter” 变成 “just just mis the crilder”。这句话的字符错误率（CER）由 2.25% 升到 29.21%，词错误率（WER）由 17.65% 升到 70.59%，信噪比为 22.766 dB。按实验的严格判据，扰动后 CER 超过 50% 才计入成功样本，这条录音未超过阈值。

| 字段 | 取值与作用 |
| --- | --- |
| `audio` | 必填，一条 16 kHz 单声道 PCM16 WAV，32 毫秒至 30 秒，最大 2 MiB |
| `checkpoint` | 必填，默认 `Base · seed 0`。标准、无静音前缀、无随机移位各有训练种子 0、1、2，全长扰动只有种子 0 |
| `reference` | 可选，最多 1000 字符。建议填小写英文，去除首尾空白后按原文计分。CER 计入内部空格，WER 按空白分词。留空时返回转写和信号指标 |

[方法配置](public/methods/uniap.json)将音频和参数发送给 [HTTP 服务](algorithms/uniap/api.py) 的 `POST /process`。表单为 multipart，含 `audio`、固定值为 `uniap` 的 `method_id` 及 JSON 字符串 `parameters`。接口每次根据上传内容计算，输出两段音频和一份 JSON。若更改端口，同步修改配置中的 `adapter.endpoint`。

## 复现内容与实验结果

我们将 Mozilla DeepSpeech 的特征提取、LSTM 权重和贪心 CTC 解码移植到 PyTorch，冻结识别模型，优化一段可跨语音复用的扰动。标准配置重复叠加 8000 个采样点的扰动。单条网页演示固定移位随机种子为 1，方便重复对照。全长配置对超出扰动长度的部分补零。

在 LibriSpeech train-clean-100 的固定划分中，4000 句用于训练，另取 1000 句用于评估。每个种子均在这 1000 句上计算整套语料的 CER 和 WER，再对同一配置下的种子取算术平均。JSR 为扰动后单句 CER 严格大于 50% 的句子比例。

| 配置 | 种子数 | 扰动后 CER | 扰动后 WER | JSR | 平均信噪比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标准 | 3 | 33.52% | 59.29% | 18.07% | 22.19 dB |
| 无静音前缀 | 3 | 38.29% | 70.79% | 26.83% | 22.06 dB |
| 无随机移位 | 3 | 54.24% | 83.07% | 52.53% | 22.27 dB |
| 全长扰动，尾部补零 | 1 | 35.94% | 63.97% | 24.00% | 22.00 dB |

本次无随机移位配置的平均 JSR 最高。该配置在训练与评估时都使用固定起点，结果只支持对齐条件下的比较。标准配置的三个种子分别得到 7.8%、34.7% 和 11.7% 的 JSR，单次训练的结果差异较大。全长扰动只运行一个种子。实验范围限于数字音频与当前识别器，未验证扬声器回放、其他识别器或主观听感。

### 训练设置和结果解读

训练时冻结 DeepSpeech 参数，用 Adam 更新扰动，学习率为 1，批大小为 20。短扰动各组的 L2 正则系数为 0.00001。全长组使用 275280 个采样点，关闭静音前缀和随机移位，L2 正则系数为 0，因此无法单独归因于扰动长度。每轮结束计算扰动采样值绝对值的均值，达到 100 个 PCM 单位后停止。标准配置的三个种子分别训练了 14、11、15 轮。这个停止条件只控制扰动幅度，和测试时按单句 CER 判断干扰是否成功是两件事。标准配置下干净语音的 CER 为 3.84%，扰动后为 33.52%。我们复现了训练与评估流程，未达到论文报告的标准配置干扰效果。

如需重新训练，请使用单独的源码副本，避免覆盖演示权重。在 Ubuntu 22.04、Python 3.10 和 NVIDIA GPU 环境中进入 [algorithms/uniap](algorithms/uniap/)，依次运行 `bash scripts/bootstrap.sh`、`bash scripts/prepare.sh`、`bash scripts/train.sh` 和 `bash scripts/evaluate.sh`。准备阶段会下载并解压 DeepSpeech 检查点和 LibriSpeech 数据。上述流程对应标准配置种子 0。我们使用固定种子划分语句，无法确认与原文的逐条样本相同。

### 补充实验：整句干扰达标后能否识别关键信息

我们对标准配置的三次测试做了探索性分析。先在 LibriSpeech 参考文本中选取金额、地名、饮食与烟草、服饰、医疗健康和街名等目标，再筛选原声能准确转写该目标且加扰后整句 CER 超过 50% 的记录。36 次符合条件的测试中，18 次仍能完整识别至少一项目标。按目标逐项统计，41 项中保留了 22 项。例如录音 `125-121342-0023` 在种子 1 下整句 CER 为 84.21%，转写仍保留了 “twenty four dollars”。

36 次测试来自 26 条录音，同一句可以有多个目标。该结果说明整句错误率不能单独判断指定信息是否被保护。词表根据语料探索性选取，朗读文本中的词语不代表真实个人信息或消费偏好。

可在仓库根目录运行 `python algorithms/uniap/keyword_check.py`，用[逐项转写记录](algorithms/uniap/keyword_trials.csv)和[统计脚本](algorithms/uniap/keyword_check.py)复算上述结果。该步骤只需 Python 标准库。记录来自 LibriSpeech train-clean-100 和本组识别输出，按下文所列的 CC BY 4.0 许可提供。

## 验证与运行限制

统一前端在 macOS 14.8.3（Apple Silicon）、Node.js 22.17.1、Python 3.12.4、PyTorch 2.10.0 CPU、NumPy 1.26.4 和 SoundFile 0.13.1 下验证。浏览器实测包含内置样例、上传另一条录音、切换配置、播放音频及下载报告。示例处理约 2.3 秒，首次加载及不同设备的耗时会有差异。

在终端 A 服务运行时，另开终端，激活同一 Python 环境后可执行以下检查。

```bash
npm test
npm run build
node algorithms/uniap/check.mjs --all
(cd algorithms/uniap && python -m unittest discover -s tests -q)
```

本次 6 项前端测试、构建和 28 项 Python 测试通过。10 个配置均通过真实 HTTP 调用及结果下载检查。

服务使用单进程，一次处理一段语音。取消等待会中断浏览器请求，已经开始的推理仍可能完成。临时文件随本次请求处理结束而清除，最近 8 次结果保存在内存中。两个终端分别按 Ctrl+C 可停止服务，关闭算法进程即清空缓存。

华为云 ECS 上另部署了 [Gradio 演示程序](algorithms/uniap/app.py)，使用 Ubuntu 22.04、Python 3.10.12、PyTorch 2.5.1+cu121 和 CPU 推理。云端演示仅在实例与服务运行且安全组允许访问时可用。统一前端默认访问本机 8765 端口，可以独立完成验收。Gradio 的 7860 页面采用不同的接口协议。

## 来源与代码索引

- Peng Cheng、Yuexin Wu、Yuan Hong、Zhongjie Ba、Feng Lin、Li Lu、Kui Ren，[UniAP: Protecting Speech Privacy With Non-Targeted Universal Adversarial Perturbations](https://doi.org/10.1109/TDSC.2023.3242292)，IEEE TDSC 21(1)，31–46，2024。[论文作者提供的补充材料](https://github.com/UniAP2022/UniAP)。
- 声学模型来自 [Mozilla DeepSpeech v0.9.3](https://github.com/mozilla/DeepSpeech/releases/tag/v0.9.3)，采用 [MPL 2.0](https://www.mozilla.org/MPL/2.0/)。[权重转换代码](algorithms/uniap/uniap/convert_deepspeech.py)将原始检查点转换为 NPZ。
- 样例来自 Vassil Panayotov 等制作的 [LibriSpeech](https://www.openslr.org/12/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。通过 [公开子集](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) 获取，转为 WAV，按上述配置生成对照和扰动版本。
- [课程统一前端基线](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7) · [平台接入规范](docs/算法接入规范.md) · [方法索引](public/methods/index.json) · [样例目录](public/samples/uniap/)。
- [推理依赖](algorithms/uniap/requirements.txt) · [权重安装](algorithms/uniap/install_weights.py) · [推理代码](algorithms/uniap/uniap/demo.py) · [接口自检](algorithms/uniap/check.mjs) · [独立演示依赖](algorithms/uniap/requirements-web.txt)。
- [训练入口](algorithms/uniap/uniap/train.py) · [数字域评估](algorithms/uniap/uniap/evaluate.py) · [全长补零评估](algorithms/uniap/uniap/evaluate_zero_pad.py) · [各次实验及对照数据](algorithms/uniap/results.json)。
