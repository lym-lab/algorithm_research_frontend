# A022 EchoMark 语音抗合成保护

> 课程：语音识别与合成课程大作业 · 成员：赵妍（选题表登记 1 人）
>
> 单人提交 · 选题：A022 EchoMark（非开源选题） · GitHub：Diana366

本项目复现论文 **EchoMark: A Practical Audio Disruption Scheme for Anti-Synthesis Protection** 的数字信号处理核心，并接入课程统一算法展示平台。用户可上传 WAV/MP3 等语音，在浏览器内完成四层随机回声与轻量高斯噪声保护，试听、下载保护音频及 JSON 指标报告。整个流程只使用 CPU，不需要模型权重或训练数据。

## 已完成内容

- 四层随机化回声：延迟为 `d0`、`2d0`、`d0±抖动`、`3d0±抖动`，增益为 `α`、`α/2`、`α/3`、`α/4`。
- 随时间衰减的回声包络、可调高斯噪声、峰值归一化和固定随机种子。
- React/Vite 网页接入：素材上传、参数表单、原音/保护音试听、结果和实验报告下载。
- Python 离线命令行版本，便于批量处理 WAV 和复现实验。
- 一段 8.09 秒语音的项目自有样例与处理报告。
- 契约测试与确定性算法测试。演示页已部署到华为云 ECS，使用 Nginx 提供服务，并通过 SSH 转发验证网页入口和方法配置。
- 在华为云 ECS 复跑 AISHELL-1 扩样实验，覆盖 20 位说话人的 60 条语音和 5 种条件，共 300 条记录。EchoMark 条件的 STOI 为 0.46094 ± 0.08639（均值 ± 样本间标准差）。
- SNRseg、STOI、PESQ 评价，以及普通噪声、普通混响、单层回声对比实验。
- Wiener 去噪和预加重净化后的初步鲁棒性筛查。

## 快速运行

需要 Node.js 22 或更新的 LTS 版本：

```bash
npm install
npm run dev
```

在“方法集合”中选择“EchoMark 语音抗合成保护”，或直接访问 `#/methods/a022_echomark`。

```bash
npm test
npm run build
```

Python 离线处理：

```bash
cd algorithms/a022_echomark
python -m pip install -r requirements.txt
python echomark.py input.wav protected.wav --report report.json
```

## 参数说明

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| 基础延迟 `d0` | 100 ms | 控制四层回声间隔，支持 25–800 ms |
| 回声增益 `α` | 1.2 | 论文采用值；越大，扰动越明显 |
| 噪声方差 | 0.0005 | 默认兼顾可听性；论文标称 0.05 可做强扰动实验 |
| 延迟抖动 | 50 samples | 打破固定周期，增加简单滤波消除难度 |
| 随机种子 | 42 | 保证结果可复现 |

## 当前样例结果

使用 22.05 kHz 单声道、8.09 秒英语语音，参数为 `d0=100 ms`、`α=1.2`、噪声方差 `0.0005`、抖动 `50 samples`：

| 指标 | 结果 |
| --- | ---: |
| 波形相关系数 | 0.69195 |
| SNR | -0.737 dB |
| 原始 RMS | 0.097437 |
| 保护后 RMS | 0.146799 |
| 峰值 | 0.98 |

这些指标用于检查处理强度和程序正确性，不等同于论文中的防克隆成功率。论文完整结论还需扬声器播放、手机重录，再送入 MockingBird、FishSpeech 或 GPT-SoVITS 等模型进行受控对比。本次提交明确标注为数字核心复现，不虚构未完成的模型实验。

扩展受控实验在当前样例上得到：

| 条件 | SNRseg / dB | STOI | PESQ-WB | 相关系数 |
| --- | ---: | ---: | ---: | ---: |
| EchoMark | -1.5378 | 0.74875 | 1.04200 | 0.68445 |
| 普通高斯噪声 | 8.6124 | 0.96897 | 1.09241 | 0.98138 |
| 普通混响 | -0.9492 | 0.82749 | 1.10962 | 0.68767 |
| 单层固定回声 | 3.4067 | 0.83171 | 1.09023 | 0.75962 |
| EchoMark + Wiener 去噪 | -1.0883 | 0.66702 | 1.04767 | 0.64288 |

这里的 PESQ 分数均偏低，说明当前 `α=1.2` 演示配置扰动较强；这些数字只能比较输入侧音质，不能代替克隆输出的防御成功率。

## 项目结构

```text
public/methods/a022_echomark.json       方法页面与参数配置
public/samples/a022_echomark/           原音、保护音、指标报告
src/services/algorithms.js              浏览器版 EchoMark 核心
algorithms/a022_echomark/echomark.py    Python 离线版本
tests/contract.test.js                  配置和算法测试
docs/课程大作业报告.md                   报告正文
docs/验收演示流程.md                     7+1+2 分钟现场流程
docs/华为云部署.md                       部署步骤
```

## 局限与后续工作

已实现论文 DSP 核心、交互演示和三组手机重录。现有指标反映输入语音质量。下游克隆模型的输出效果仍需受控对照验证。

论文页面：https://www.techscience.com/cmc/v89n2/68799/html

## AISHELL-1 扩样实验

使用 AISHELL-1 测试集子集，20 位说话人各 3 条，共 60 条语音。五个配对条件产生 300 行输入侧指标。按顺序运行以下脚本（前两步需要网络和算法依赖，画图另需 matplotlib）：

```text
python scripts/fetch_aishell_subset.py
python scripts/evaluate_aishell_subset.py
python scripts/plot_aishell_subset.py
```

结果写入 `outputs/aishell-test-results/`。使用扩样部署包时，输入与校验清单已随包提供，可直接从评估脚本开始。云端流程见 [华为云部署](docs/华为云部署.md)。

## 本组提交分支

源代码、样例和复跑脚本位于 [Diana366 的 EchoMark 提交分支](https://github.com/Diana366/algorithm_research_frontend/tree/a022_echomark_submission)。

- [课程报告](docs/课程大作业报告.md)
- [华为云部署说明](docs/华为云部署.md)
