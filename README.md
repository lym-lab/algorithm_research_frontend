[安装环境](#5-环境与安装) · [第一次运行](#6-启动与运行) · [试听与核对结果](#7-样例与实际结果) · [实验复算](docs/实验复算.md)

[项目一 · 潜空间音频水印](https://1.95.193.220:18443/#/methods/speech_latent_watermark) · [项目二 · 说话人特征量化保护](https://1.95.193.220:18443/#/methods/speech_privacy_porcupine) · 项目三 · [WAKE 音频后置水印](public/methods/audio_wake_watermark.json)（本机运行）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A004, N012, N041 |
| 选题名称 | 潜空间音频水印、说话人特征量化保护与 WAKE 音频后置水印复现 |
| 组长 | 周钰雨(3124), GitHub: echofolivion, 完成潜空间音频水印与说话人特征量化保护复现验证 |
| 组员 | 梁爱莎(225),  GitHub: li11-tech,完成音频后置水印的复现验证 |
| 组员 | GitHub: li11-tech, 完成 WAKE 音频后置水印复现与课程平台接入（姓名、学号待补） |
| 方法 ID | [`speech_latent_watermark`](public/methods/speech_latent_watermark.json) · [`speech_privacy_porcupine`](public/methods/speech_privacy_porcupine.json) · [`audio_wake_watermark`](public/methods/audio_wake_watermark.json) |
| 本组仓库与提交分支 | https://github.com/echofolivion/algorithm_research_frontend |

潜空间音频水印解决录音转码后，能否完整读回写入的 16 位来源编号的问题，说话人特征量化保护解决分享说话人特征时，能否减少只有极少数人使用的码字的问题。本组使用预训练模型和公开码本进行推理与校准，无需重新训练，前两项方法共用一个服务，分别输出音频和检测报告、离散码字和分布统计。第三项为 WAKE（Interspeech 2025）音频后置水印的复现：在波形 STFT 域经可逆网络写入 32 位消息，用 8 位密钥逐块控制嵌入强度，支持单/双水印与 9 类编辑攻击下的提取核对；受权重条件限制，该项仅跑通完整链路，解码尚未收敛（详见第 8 节）。

## 2. 论文与代码来源

| 研究 | 论文及作者 | 使用的基线 | 本组代码 |
| --- | --- | --- | --- |
| 音频水印 | Lovro Brulec、Sahil Karawade、Leonard Kinzinger，2026，[Latent Audio Watermarking for Robustness to Neural Codec Resynthesis](https://arxiv.org/abs/2609.25830)，arXiv 预印本 | [Munich Music Labs，59cecf7](https://github.com/Munich-Music-Labs/latent-audio-watermarking/tree/59cecf7d7cbefdddff716f843e9343e9c6ee0d00) 的 `latent` 主模型与检测头 | [嵌入、检测与重编码](algorithms/audio_protection/watermark.py) |
| 特征量化 | Mohammad Hassan Vali、Tom Bäckström，2024，[Privacy PORCUPINE: Anonymization of Speaker Attributes Using Occurrence Normalization for Space-Filling Vector Quantization](https://www.isca-archive.org/interspeech_2024/vali24_interspeech.html)，Interspeech | [Privacy-PORCUPINE，6b5ffa8](https://github.com/MHVali/Privacy-PORCUPINE/tree/6b5ffa816c3bfd3313451c568d22cf0349cf9ee8) 的 VQ 与 SFVQ 码本 | [声纹提取与量化](algorithms/audio_protection/privacy.py) · [校准与统计](algorithms/audio_protection/calibrate.py) |
| 音频后置水印 | WAKE 作者团队，2025，[WAKE: Watermarking Audio with Key Enrichment](https://arxiv.org/abs/2506.05891)，Interspeech 2025 | [thuhcsi/WAKE，43ff8d1](https://github.com/thuhcsi/WAKE/tree/43ff8d1cfeafe16bd1513eb008666fc545707b23) 的 Generator、INN 可逆块、Predictive Module 与判别器结构 | [核心模型与攻击集](algorithms/audio_wake_watermark/wake_core.py) · [课程平台接口](algorithms/audio_wake_watermark/service.py) |

课程前端基于 [lym-lab/algorithm_research_frontend 的 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)。保留 [PORCUPINE 随库许可](algorithms/audio_protection/weights/PORCUPINE-LICENSE.txt)，[EnCodec 代码](https://github.com/facebookresearch/encodec/blob/main/LICENSE) 采用 MIT 许可，[SpeechBrain 声纹模型](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) 标注 Apache-2.0。水印仓库该版本未见独立许可文件，本仓库仅提供来源和校验信息，模型权重单独管理。语音样例的署名和处理方式见第 7 节。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 16 位潜空间水印、独立盲检 | 已完成 | 在 EnCodec 量化前的连续特征上添加扰动，解码为 WAV。下载后重新上传，留空原消息检查提取结果。[推理实现](algorithms/audio_protection/watermark.py) |
| 长语音与重编码实验 | 已完成 | 在连续录音上每 3 秒重复同一条消息。分别平均各窗的检出分数和逐位 logit，再做判决。[复算首窗、多数票与平均值](algorithms/audio_protection/compare_fusion.py) |
| 说话人特征保护 | 已完成 | 从 192 维 ECAPA-TDNN 特征出发，在原方法的分段基础上按段内投影位置排序，等频分组生成新码本，用最近邻给新语音赋码。[分布统计表](algorithms/audio_protection/results/privacy.csv) |
| 课程平台接入 | 本机与华为云均已验证 | 保留两个平台示例，在[方法索引](public/methods/index.json)中追加两项。两项共用 [HTTP 适配](algorithms/audio_protection/course_api.py) 和[推理服务](algorithms/audio_protection/app.py)，支持样例、个人上传、预览及下载 |
| 云端访问 | 华为云实测通过 | 华为云 ECS 上的 [课程站点](algorithms/audio_protection/serve.py) 同时提供前端、样例和推理服务。通过 HTTPS 直接访问，使用[验收程序](algorithms/audio_protection/verify.py)核对实际返回的文件 |
| WAKE 后置水印链路 | 部分完成（链路跑通，权重未收敛） | 按官方结构纯 torch 复刻 Generator/INN/Predict Module，支持 32 位消息嵌入、正确/错误密钥提取、单/双水印与 9 类编辑攻击；[核心模型](algorithms/audio_wake_watermark/wake_core.py) · [接口服务](algorithms/audio_wake_watermark/service.py) · [结构自检](algorithms/audio_wake_watermark/verify_roundtrip.py)。本次未训练充分权重，官方 ckpt 未随仓库发布，解码 BER 接近随机 |

## 4. 输入、输出与参数

潜空间音频水印、说话人特征量化保护与 WAKE 后置水印均使用 `POST /api/course/process`，页面把音频和参数一并提交为 `multipart/form-data`。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 一条 WAV、FLAC、MP3 或 OGG | 是 | 1–30 秒，最多 12 MiB，常用 8–96 kHz 采样率，单声道或双声道。服务端混为单声道；WAKE 另统一重采样到 16 kHz、按 1 秒分块。推荐 PCM WAV |
| `method_id` | 字符串 | 是 | 由页面按第 1 节中的方法 ID 自动发送 |
| `parameters` | JSON 对象序列化后的字符串 | 是 | 下表中的选项值均为字符串。位宽 5 发送为 `"5"` |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| 水印 `mode` | 按钮，必填 | 默认 `embed`，可选 `detect` | 嵌入并检测，或只检测已有音频 |
| 水印 `bits` | 文本 | 默认 `1100010000100110` | 嵌入须填 16 个 0 或 1。仅检测时清空可盲检，填写可核对匹配位数 |
| 水印 `attack` | 下拉，必填 | 接口默认 `clean`。页面加载的样例选用 `ec6`。`mp3` 为 32 kbps。`ec24`、`ec12`、`ec6`、`ec3`、`ec1.5` 对应 EnCodec 各档 kbps。`ec24x3` 为 24 kbps 连续三次 | 嵌入一次后选择重编码条件。仅检测须用 `clean` |
| 量化 `depth` | 按钮，必填 | 默认 `5`，允许 `4`、`5`、`6` | 设置码字的位数，分别对应 16、32、64 个位置。页面使用第 1 套码本 |
| WAKE `mode` | 下拉，必填 | 默认 `embed`，可选 `extract` | 嵌入并提取核对，或只提取已有水印音频 |
| WAKE `payload` | 文本 | 默认 `10110011100011110000111100001111` | 嵌入须填 32 个 0 或 1。仅提取时留空为盲检，填写可核对匹配位数 |
| WAKE `key` | 文本 | 默认 `1,9,3,4,5,6,2,8` | 8 个 1~9 的整数，逗号分隔，分别控制 8 个可逆块；提取须使用同一密钥 |
| WAKE `attack` | 下拉，必填 | 默认 `clean`，另支持 `NA/UD/RN/PN/LF/HF/BF/BA/DA/SA` | 嵌入后施加对应编辑攻击再提取；`NA` 为原始对照 |
| WAKE `double_watermark` | 开关 | 默认关闭 | 开启后在第一条水印上再随机嵌入第二条水印，对应双水印场景 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `marked.wav` 和可选的 `ec6.wav` 等 | 24 kHz 单声道 PCM16 WAV | 嵌入模式生成水印音频。选择重编码后另附重编码结果，文件名由 `attack` 决定 |
| `latent.json` | JSON | 两种水印模式都返回。包括检出分数、阈值、分窗结果和读回消息。未通过检测时 `decoded_bits` 为空 |
| `code.json`、`porcupine.json` | JSON | 前者含位宽、码本、索引和二进制码字，后者另含普通 VQ 对照和留出集计数。不会生成变声音频或导出原始声纹向量 |
| WAKE `marked.wav` | 16 kHz 单声道 PCM16 WAV | WAKE 嵌入模式生成的水印音频，长度与上传音频一致 |
| WAKE `attacked_<攻击>.wav` | 16 kHz 单声道 PCM16 WAV | 选择非 `clean` 攻击时另附攻击后的音频 |
| WAKE `report.json` | JSON | 含 checkpoint 步数、载荷、密钥、攻击类型、SNR、PESQ、提取位序列、BER 与耗时；提取模式返回读回位序列与 BER（盲检时 BER 为空） |
| `方法ID_parameters.json` | JSON | 点击结果区的“参数”下载，保存方法版本、参数与文件名 |

## 5. 环境与安装

潜空间音频水印与说话人特征量化保护实测系统为 Windows 11 专业版 x64，Python 3.12.10、Node.js 25.9.0、npm 11.12.1、React 19.2.8 和 Vite 6.4.3。推理使用 PyTorch 与 torchaudio 2.11.0、EnCodec 0.1.1、SpeechBrain 1.1.0、Flask 3.0.0 和 Waitress 3.0.2。完整依赖见 [package.json](package.json) 和 [requirements.txt](algorithms/audio_protection/requirements.txt)。本机为 i7-12700KF、32 GB 内存、RTX 3080 12 GB，GPU 环境使用 CUDA 12.8 版 PyTorch。CPU 也已验证。以上是实测配置，未测最低内存或显存。

**准备权重。** 本仓库不含模型、码本或 Python 环境。潜空间音频水印与说话人特征量化保护两个独立项目的 `project/weights/` 合计包含 4 个模型文件、30 个原始码本和本组生成的 `calibration.npz`。独立网盘链接: https://pan.baidu.com/s/1-KAbDzoFZov0IeqPeYwLZQ?pwd=a7wj 提取码: a7wj。将权重解压后放到 `algorithms/audio_protection/weights/`。[文件清单](algorithms/audio_protection/assets.json)记录下载源、大小和 SHA-256。[实验复算](docs/实验复算.md)中已说明如何从公开来源恢复资源。

**WAKE 后置水印环境。** 该项在 Linux x64、Python 3.12、PyTorch 2.14.0+CPU 上验证，依赖见 [audio_wake_watermark/requirements.txt](algorithms/audio_wake_watermark/requirements.txt)（numpy、scipy、soundfile、pesq、matplotlib、Flask）。本次只在 CPU 上跑通链路，未在 GPU 上训练或评测，未提供可核验的 GPU 型号、最低显存与完整耗时；仓库 `.gitignore` 排除 `*.pt`，权重不随提交。可按[该项目录说明](algorithms/audio_wake_watermark/README.md)本地训练冒烟权重，或在官方权重发布后直接放入 `checkpoints/`。

## 6. 启动与运行

### 已部署的华为云演示

[部署配置]潜空间音频水印与说话人特征量化保护部署使用华为云 ECS，Ubuntu 24.04、4 vCPU、8 GiB 内存。浏览器通过 HTTPS 访问 18443 端口，无需邀请或云主机账号。模型服务仅在服务器本机监听，页面和接口共享同一来源。当前演示实例租期至北京时间 2027 年 1 月 18 日，之后仍可使用本机方案。

| 项目 | 打开后选择“用样例试一试”，再点“开始处理” | 验收结果 |
| --- | --- | --- |
| [潜空间音频水印](https://1.95.193.220:18443/#/methods/speech_latent_watermark) | 选 EnCodec 6 kbps，下载重编码 WAV 后留空消息独立检测 | 16 位全部恢复 |
| [说话人特征量化保护](https://1.95.193.220:18443/#/methods/speech_privacy_porcupine) | 保留 5 位，查看两份 JSON 结果 | 码字 01010 |

两项推理分别有自己的模型、参数和输出。上传内容将发往该站点，请仅使用获得授权的非敏感音频。

### 本机开发与复测

**终端一**在仓库根目录启动推理服务。

```powershell
.\.venv\Scripts\python.exe .\algorithms\audio_protection\app.py --port 8765
```

打开[就绪检查](http://127.0.0.1:8765/api/info)，应看到 `ready` 为 `true`、`missing` 为空。两个配置的 `adapter.endpoint` 均指向 `http://127.0.0.1:8765/api/course/process`。如修改服务端口，须同时修改[水印配置](public/methods/speech_latent_watermark.json)和[量化配置](public/methods/speech_privacy_porcupine.json)。同一端口还提供[单机实验台](http://127.0.0.1:8765/)，便于查看波形和逐位对照。

**终端二**在同一根目录启动课程前端。

```powershell
npm.cmd run dev -- --port 5173 --strictPort
```

1. 打开[语音实验台](http://127.0.0.1:5173/)。点击“用样例试一试”，确认消息为 `1100010000100110`，保留 EnCodec 6 kbps，点击“开始处理”。切换原声、水印、重编码试听，点击结果区的 `ec6.wav` 下载。
2. 选择“仅检测”。重编码自动锁定为“不重编码”。确认原消息为空，用“导入音频”选择刚下载的 `ec6.wav`，再次处理并核对读回的 16 位。
3. 在顶部切换到“说话人量化”，保留 5 位并运行。打开 `code.json` 核对码字 `01010`。点击码本索引或拖动图下的滑块可比较两个码本在该位置的人数。
4. 点击结果区的文件名或“参数”保存记录。移除录音时点击原声文件名旁的 ×。从[方法库](http://127.0.0.1:5173/#/catalog)可按名称检索课程项目及平台示例。结束后在两个终端分别按 Ctrl+C。

### 从源代码复现云端的运行方式

完成第 5 节准备工作后，可在开发机的仓库根目录执行以下命令。18765 端口须空闲，若有其他本地服务占用此端口，请先核对进程。这一过程把课程网页与算法放到同一个服务中，无需运行上面的两个开发服务。

```powershell
npm.cmd run build -- --outDir algorithms/audio_protection/dist
.\.venv\Scripts\python.exe .\algorithms\audio_protection\serve.py
```

另开终端执行 `.\.venv\Scripts\python.exe .\algorithms\audio_protection\verify.py`。程序读取服务返回的配置和公开样例，检查 6 kbps 重编码、下载后重新上传盲检、5 位量化、分段试听及文件访问限制。访问地址为 `http://127.0.0.1:18765/`。打包提交时排除 `dist` 和权重。

### WAKE 后置水印本机运行

**终端一**启动 WAKE 推理服务（端口 8766，与前两项方法的 8765 互不冲突）：

```bash
cd algorithms/audio_wake_watermark
pip install -r requirements.txt
python3 service.py --ckpt checkpoints/wake_toy.pt --port 8766
```

打开[就绪检查](http://127.0.0.1:8766/api/course/info)，应返回 `ok: true`、`params` 为 2,739,602。方法配置的 `adapter.endpoint` 指向 `http://127.0.0.1:8766/api/course/process`；修改端口须同步修改 [audio_wake_watermark.json](public/methods/audio_wake_watermark.json)。

**终端二**在仓库根目录启动课程前端：

```bash
npm install
npm run dev -- --port 5173 --strictPort
```

1. 打开[方法库](http://127.0.0.1:5173/#/catalog)，按名称检索“WAKE 音频后置水印”。
2. 点击“用样例试一试”，确认载荷 `10110011100011110000111100001111`、密钥 `1,9,3,4,5,6,2,8`、攻击 `clean`，点击“开始处理”，试听 `marked.wav` 并打开 `report.json` 核对 SNR、PESQ 与 BER。
3. 切换到“仅提取”，上传刚下载的水印音频，使用同一密钥提取；留空载荷可做盲检，填写载荷可核对 BER。
4. 需要复测 9 类攻击或双水印时，在下拉框选择对应攻击或开启“双水印二次嵌入”。结束后两个终端分别 Ctrl+C。

脱离前端也可用命令行复测：`python3 wake_cli.py embed/extract ...`，参数见[该项目录说明](algorithms/audio_wake_watermark/README.md)。

## 7. 样例与实际结果

以下三次处理使用同一段 9 秒朗读及其衍生音频。样例来自 [LibriSpeech test-clean](https://www.openslr.org/12/)（Panayotov 等，2015，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），语句编号 `1089-134686-0000`。原始录音经截取、重采样和峰值归一化，水印输出另经嵌入与指定编码处理。

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 嵌入并重编码 | [原音 WAV](public/samples/speech_latent_watermark/input.wav) | [水印 WAV](public/samples/speech_latent_watermark/marked.wav) · [重编码 WAV](public/samples/speech_latent_watermark/ec6.wav) · [检测 JSON](public/samples/speech_latent_watermark/latent.json) | [embed、16 位消息、ec6](public/samples/speech_latent_watermark/embed-parameters.json) | 三个窗口各错一位，合并后 16 位全对，GPU 检出分数约 0.9835 |
| 独立盲检 | [上一行的重编码 WAV](public/samples/speech_latent_watermark/ec6.wav) | [盲检 JSON](public/samples/speech_latent_watermark/blind.json) · [截图](public/samples/speech_latent_watermark/blind.png) | [detect、clean、不传 bits](public/samples/speech_latent_watermark/blind-parameters.json) | `original_bits` 为 `null`，读回 `1100010000100110` |
| 说话人量化 | [同一原音 WAV](public/samples/speech_privacy_porcupine/input.wav) | [码字](public/samples/speech_privacy_porcupine/code.json) · [报告](public/samples/speech_privacy_porcupine/porcupine.json) · [分布图](public/samples/speech_privacy_porcupine/privacy.png) | [depth 为 5](public/samples/speech_privacy_porcupine/parameters.json) | 归一化索引 10，码字 `01010`，普通 VQ 索引 19。两个码本独立编号 |
| WAKE 单水印嵌入 | [原始 WAV](public/samples/audio_wake_watermark/input.wav) | [水印 WAV](public/samples/audio_wake_watermark/marked.wav) · [报告 JSON](public/samples/audio_wake_watermark/report.json) · [频谱对比](public/samples/audio_wake_watermark/spectrogram_compare.png) | embed、载荷 `10110011100011110000111100001111`、密钥 `1,9,3,4,5,6,2,8`、clean | 3 秒 16 kHz 语音，SNR 32.62 dB、PESQ 2.453；冒烟权重下 BER 0.5625（接近随机），仅核对链路与扰动幅度，不代表鲁棒性 |

云端网页实测截图可查看[水印结果](public/samples/speech_latent_watermark/platform.png)和[量化结果](public/samples/speech_privacy_porcupine/platform.png)。

## 8. 验证与已知限制

在仓库根目录执行以下命令。测试需要完成第 5 节的权重补充，不要求下载两套完整语料。

```powershell
npm.cmd test
npm.cmd run build
Push-Location .\algorithms\audio_protection
& ..\..\.venv\Scripts\python.exe -m unittest -v test_course test_lab
Pop-Location
```

- 前端 9 项测试通过，生产构建成功。后端 14 项测试在 CPU、CUDA 上分别通过，包括两种方法交替运行、重新上传、错误参数、结果过期和逐行复算。新版网页经本机和云端浏览器实测，覆盖检索、样例、另选文件、对比试听、下载和 320 至 1440 像素的布局。
- 在 40 条语音上，EnCodec 6 kbps 下首窗完整恢复 11 条，三窗融合恢复 25 条。同批 40 条都检出水印，检出不代表编号完整。该实验只使用本地编解码，未测真实社交平台转发。
- 原论文的 Common Voice 16.1 特征未随仓库提供。量化实验改用 Speech Commands v0.02，1,024 人校准、另 1,024 人留出。5 位下五套码本的平均 KL 散度从 87.37 降到 11.84 bit，平均空箱由 8 个降到 1 个。此指标不能证明身份匿名。
- 本机 9 秒样例的一次 GPU 服务端计时为嵌入并重编码 0.429 秒、盲检 0.015 秒、量化 0.447 秒。CPU 上从原音重新嵌入后分数约 0.9836，同样读回 16 位。首次加载、设备和音频长度都会影响时间及数值。
- 华为云 CPU 验收使用同一条 9 秒录音。经 EnCodec 6 kbps 重编码后，检出分数为 0.983508，匹配 16/16 位。下载本次输出再上传，留空原消息，盲检读回 `1100010000100110`。另一项使用 5 位码本，得到 `01010`。表内样例 JSON 保留本机 GPU 运行时的原始计时。网页截图显示的是该次浏览器请求的耗时。
- 本机开发接口允许本机开发端口 5173 和预览端口 4173 访问。云端由同源 HTTPS 入口转发给本机的 18765 端口。每次处理一个任务，忙时返回 429。取消等待会中断浏览器请求，已开始的计算可能继续。
- 接口不把上传的录音写入项目目录。课程页面的结果仅存于服务进程内存，最长 15 分钟，最多保留最近 16 批，超出容量优先移除最早一批。关闭服务会清空结果。仅处理已获授权的素材。
- WAKE 后置水印本次为**部分完成**：模型结构、嵌入/提取链路、单/双水印与 9 类攻击流程已在 CPU 上跑通，`verify_roundtrip.py` 结构自检通过；但随附冒烟权重仅训练 100 步，Predict Module 未收敛，解码 BER 约 0.5（随机水平），SNR/PESQ 只能反映嵌入扰动幅度，不能作为水印鲁棒性结论。
- WAKE 本次未运行完整规模训练与评测，未提供可核验的 GPU 型号、最低显存与完整耗时数值；官方仓库未发布 checkpoint，TFG 相关实验不在本次复现范围。后续拿到官方权重后，放入 `algorithms/audio_wake_watermark/checkpoints/` 即可直接加载，无需改代码。
- WAKE 服务同样只在内存保留结果：每次处理一个任务，取消等待会中断浏览器请求，已开始的计算可能继续；音频统一重采样到 16 kHz、单声道，按 1 秒分块，长音频末尾不足 1 秒补零。

## 9. 附加文档

- [实验复算、权重来源与指标说明](docs/实验复算.md) · [本组算法源码](algorithms/audio_protection/) · [资源清单](algorithms/audio_protection/assets.json)
- [水印样例目录](public/samples/speech_latent_watermark/) · [量化样例目录](public/samples/speech_privacy_porcupine/) · [单机实验台样例](algorithms/audio_protection/results/demo/)
- [WAKE 后置水印源码与说明](algorithms/audio_wake_watermark/README.md) · [WAKE 样例目录](public/samples/audio_wake_watermark/) · [WAKE 方法配置](public/methods/audio_wake_watermark.json)
- [平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [自查清单](docs/接入自查清单.md)
- [贡献指南](CONTRIBUTING.md) · [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [PR 模板](.github/pull_request_template.md)
