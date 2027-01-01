# A015、A034、A112：语音生成内容保护平台（MelShield / POP / AWARE）

> 组号为 A015、A034、A112；模型权重下载见第 5 节（百度网盘）；PR 标题可在 GitHub PR 页面随时 Edit。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A015、A034、A112 |
| 选题名称 | 语音生成内容保护平台：MelShield / POP / AWARE 三篇论文的复现与统一接入 |
| 成员 | 黄蔚超（GitHub：[@wei12651](https://github.com/wei12651)）——统一平台 + MelShield；邵永冉（GitHub：[@syr1120241278](https://github.com/syr1120241278)）——POP + AWARE |
| 方法 ID | `group_xx_melshield`、`group_xx_pop`、`group_xx_aware` |
| 本组仓库与提交分支 | [wei12651/algorithm_research_frontend](https://github.com/wei12651/algorithm_research_frontend) · 分支 [`group_XX_submission`](https://github.com/wei12651/algorithm_research_frontend/tree/group_XX_submission) |

本项目面向语音生成内容保护的两类需求：**来源验证**（生成时或发布前嵌入可检测水印）与**主动防御**（阻止他人用少量语音微调克隆模型）。本组在本地复现了 MelShield、POP、AWARE 三篇论文的推理链路，并接入同一套 FastAPI 算法服务与标准前端：输入一段语音，即可得到保护后的音频与 JSON 指标报告。三个方法在同一段 9.66 秒英文语音（LJSpeech `LJ001-0001.wav`）上均完成真实推理：MelShield 嵌入 32 位水印（非盲验证，0/32 比特错误）、POP 施加 L∞ 受限对抗扰动（无载荷，代理 VITS 的 Mel 重构损失 0.4885 → 0.3058，下降 37.4%）、AWARE 嵌入 20 位对抗水印（盲检测，0/20 比特错误）。

## 2. 论文与代码来源

| 方法 | 论文 | 使用的 baseline / 开源项目 | 本组算法代码位置 | 许可证与说明 |
| --- | --- | --- | --- | --- |
| MelShield | *MelShield: Robust Mel-Domain Audio Watermarking for Provenance Attribution of AI Generated Synthesized Speech*，ACISP 2026 | [`RaynorYutongJin/Mel_Shield`](https://github.com/RaynorYutongJin/Mel_Shield) @ [`bddfe88`](https://github.com/RaynorYutongJin/Mel_Shield/commit/bddfe88fd084e8dc0675a7f2e436d00110231069)；声码器使用 DiffWave（[`lmnt-com/diffwave`](https://github.com/lmnt-com/diffwave)）的 LJSpeech 22.05 kHz 权重 | [`algorithms/Mel_Shield/`](algorithms/Mel_Shield/README.md) + [`algorithms/app/adapters/melshield.py`](algorithms/app/adapters/melshield.py) | Apache 2.0（[LICENSE](algorithms/Mel_Shield/LICENSE)）；DiffWave 原 notices 见基线仓库，权重不入库；样例语音来自公开数据集 LJSpeech |
| POP | *Mitigating Unauthorized Speech Synthesis for Voice Protection*（Zhang, Yang, Wang, Huang, Cao, Ye, Hao），LAMPS@CCS 2024，[arXiv:2410.20742](https://arxiv.org/abs/2410.20742) | [`wxzyd123/Pivotal_Objective_Perturbation`](https://github.com/wxzyd123/Pivotal_Objective_Perturbation) @ [`38f27f1`](https://github.com/wxzyd123/Pivotal_Objective_Perturbation/commit/38f27f11a3d311280e992666d421043300527df4)；代理权重为官方 VITS（[`jaywalnut310/vits`](https://github.com/jaywalnut310/vits)）LJSpeech `pretrained_ljs.pth` | [`algorithms/POP/`](algorithms/POP/README.md) + [`algorithms/app/adapters/pop.py`](algorithms/app/adapters/pop.py) | 基线仓库未附 LICENSE 文件，版权归论文作者；本组仅用于课程复现，不再分发权重 |
| AWARE | *AWARE: Audio Watermarking with Adversarial Resistance to Edits*（Pavlović, Stanarević, Nedić, Kovačević, Djurović），[arXiv:2510.17512](https://arxiv.org/abs/2510.17512)（2025） | [`deepmark/aware`](https://github.com/deepmark/aware) @ [`402041a`](https://github.com/deepmark/aware/commit/402041acf65eeb3f03a09381ace9f091ac318cef) | [`algorithms/aware/`](algorithms/aware/README.md) + [`algorithms/app/adapters/aware.py`](algorithms/app/adapters/aware.py) | MIT（[LICENSE](algorithms/aware/LICENSE)）；检测器随机初始化后冻结，无预训练权重 |

本组算法代码以快照形式随本次提交分支提供，入口说明见 [algorithms/README.md](algorithms/README.md)；模型权重、虚拟环境与任务数据均未提交。

## 3. 本组实现内容

**分工概述**：成员黄蔚超负责统一平台（FastAPI 服务、单页演示、适配器框架、GPU 互斥锁、测试与文档）和 MelShield 的复现、复核；成员邵永冉负责 POP 与 AWARE 的复现、复核及平台适配。三篇论文均只做推理侧复现，未重新训练模型，也未修改论文核心算法。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| MelShield 复现与平台适配（Mel 域扩频水印 + DiffWave 重合成 + 非盲解码） | 已完成 | [`algorithms/app/adapters/melshield.py`](algorithms/app/adapters/melshield.py)；样例实测 0/32 比特错误；复核记录见[验收清单](algorithms/docs/三方法对接与验收清单.md) |
| MelShield 复核（作者样例交叉校验、11 项攻击、α 扫描、失真分解） | 已完成 | [`algorithms/Mel_Shield/Mel_shield1.0/MelShield/tools/eval_robustness.py`](algorithms/Mel_Shield/Mel_shield1.0/MelShield/tools/eval_robustness.py) 与[验收清单](algorithms/docs/三方法对接与验收清单.md) |
| POP 复现（官方 `pretrained_ljs.pth` 代理、POP/ESP 符号梯度扰动、损失与 SNR 指标） | 已完成 | [`algorithms/POP/pop_surrogate.py`](algorithms/POP/pop_surrogate.py)、[`algorithms/app/adapters/pop.py`](algorithms/app/adapters/pop.py)；发现官方 config 与权重不符并按键形状反推结构严格加载（见验收清单 C 节） |
| AWARE 复现（16 kHz 嵌入、冻结随机检测器盲检、每任务保存 `detector.pt`） | 已完成 | [`algorithms/app/adapters/aware.py`](algorithms/app/adapters/aware.py)、[`algorithms/aware/src/`](algorithms/aware/src)；离线压缩/重采样测试见 `aware/robust_test.py` |
| 统一 FastAPI 服务（保护→验证闭环、GPU 互斥锁、缺权重提示、24 小时任务清理、20 MB 上传限制） | 已完成 | [`algorithms/app/server.py`](algorithms/app/server.py)、[`algorithms/app/static/`](algorithms/app/static)；`python -m pytest tests` 12 项通过 |
| 标准前端接入：3 份方法配置 + 3 组真实输入输出样例 + CORS 契约接口 `POST /api/process/{method}` 与 JSON 报告路由 | 已完成 | [`public/methods/group_xx_melshield.json`](public/methods/group_xx_melshield.json)、[`group_xx_pop.json`](public/methods/group_xx_pop.json)、[`group_xx_aware.json`](public/methods/group_xx_aware.json)、[`public/samples/`](public/samples/)；`npm test`、`npm run build` 通过 |
| 算法级改进（如 POP 多段滑窗、AWARE 检测器共享、MelShield 自适应 α） | 未完成（不在本次范围） | 本次工作为论文复现、工程接入与系统复核 |

相对基线的具体改动（新增/修改了哪些文件、POP 两处复核发现、MelShield 交叉校验、AWARE 离线测试）汇总在 [algorithms/README.md](algorithms/README.md) 与[三方法对接与验收清单](algorithms/docs/三方法对接与验收清单.md)。

## 4. 输入、输出与参数

三个方法都只需一段音频输入；前端会校验格式与大小，算法服务再次按真实解码能力与时长校验。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频：wav / mp3 / m4a / flac / ogg（配置 `accept: ["audio/*"]`） | 是 | 单文件 ≤ 20 MB；MelShield 0.3–30 秒，POP 0.5–20 秒，AWARE 0.5–30 秒 |

**MelShield 参数**

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `alpha` | number | 默认 `0.02`，范围 `0.005–0.1`，步长 `0.005` | 水印强度：越大越抗噪，音质损失越大 |
| `key` | integer | 默认 `1234`，`≥ 0` | 扩频水印密钥；解码需要同一 key |
| `freq_start` | integer | 默认 `20`，`0–79` | 嵌入频段起始 Mel 频点 |
| `freq_end` | integer | 默认 `55`，`1–80` | 嵌入频段结束 Mel 频点（需大于 `freq_start`） |
| `bits` | text | 默认留空，最长 256 | 0/1 载荷字符串；留空时按 `seed` 生成 32 位，填写时长度 4–256 位 |
| `seed` | integer | 默认 `1234`，`≥ 0` | 控制 `bits` 留空时的载荷生成与 DiffWave 采样，不影响密钥 |

**POP 参数**

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `epsilon` | number | 默认 `0.031`，范围 `0.001–0.1`，步长 `0.001` | L∞ 扰动预算；论文默认 8/255≈0.0314，越大保护越强、音质越差 |
| `mode` | select | 默认 `POP`，可选 `POP` / `ESP` | `POP` 仅扰动固定首段 8192 采样点（论文默认）；`ESP` 扰动整段（约慢 5–7 倍、PESQ≈1.25，仅作对照） |
| `steps` | integer | 默认 `200`，`10–1000` | 符号梯度优化步数 |

**AWARE 参数**

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `bits` | text | 默认留空，最长 20 | 固定 20 位 0/1 载荷；留空时由 `seed` 随机生成 |
| `seed` | integer | 默认 `1234`，`≥ 0` | 检测器初始化（随机后冻结）与载荷生成；换 seed 等于换检测器 |

**输出**

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 保护后音频 | WAV（前端 artifact `kind: "audio"`，`<原文件名>_<method>_protected.wav`） | MelShield：22.05 kHz，经 DiffWave 声码器重合成；POP：22.05 kHz，首段含 L∞ 受限扰动；AWARE：16 kHz 单声道 |
| 处理报告 | JSON（前端 artifact `kind: "json"`，`<job_id>_<method>_report.json`） | 完整处理记录：`method`、`bits_expected`/`bits_decoded`/`bit_errors`/`bit_accuracy`、`confidence`（AWARE）、`metrics{pesq, stoi, reference}`、`extra`（POP：代理重构损失、扰动 L∞、SNR、模式）、`surrogate`（POP：权重名、结构、清洁/受保护 Mel 损失）、`duration_s`、`elapsed_s`、`sample_rate`、`params`、`notes`、`job_id`、`filename`、`created_at`、`audio` 相对路径 |

## 5. 环境与安装

已验证环境：Windows 11 x64；Python 3.11.9；NVIDIA GeForce RTX 4050 Laptop 6 GB（CUDA 12.1，torch 2.5.1+cu121、torchaudio 2.5.1）；FastAPI 0.165.0；Node.js v24.20.0、npm 11.19.0。完整依赖版本、权重下载与 SHA256 校验见 [docs/环境与权重说明.md](docs/环境与权重说明.md)。

在仓库根目录执行（PowerShell）：

```powershell
python -m venv algorithms\Mel_Shield\Mel_shield1.0\MelShield\.venv
algorithms\Mel_Shield\Mel_shield1.0\MelShield\.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r algorithms\app\requirements.txt
pip install -e algorithms\aware
```

模型权重不入库，已统一打包上传百度网盘，下载后放到固定位置即可；完整说明和校验值见 [docs/环境与权重说明.md](docs/环境与权重说明.md)。

**权重下载（百度网盘）**：[voice-protection-weights-A015-A034-A112.zip](https://pan.baidu.com/s/1pN5BnYnUj-1DnLmqMXADDw?pwd=6yv3)，提取码：`6yv3`。

压缩包内包含：

| 文件 | 用途 / 放置位置（相对仓库根目录） | 大小 | SHA256 |
| --- | --- | --- | --- |
| `diffwave-ljspeech-22kHz-1000578.pt` | MelShield 的 DiffWave 22.05 kHz 声码器权重 → `algorithms/Mel_Shield/Mel_shield1.0/MelShield/models/diffwave-ljspeech-22kHz-1000578.pt` | 31,688,569 字节 | `d415d2117bb0bba3999afabdd67ed11d9e43400af26193a451d112e2560821a8` |
| `pretrained_ljs.pth` | POP 的 VITS LJSpeech 官方代理权重 → `algorithms/POP/checkpoints/pretrained_ljs.pth` | 145,599,717 字节 | `c94fb49d08ba90c598de16e7d5dec8d26bf225c1cf193a4fba05eb2dbda5a561` |

下载并解压后，在仓库根目录执行（目录不存在会自动创建）：

```powershell
New-Item -ItemType Directory -Force algorithms\Mel_Shield\Mel_shield1.0\MelShield\models | Out-Null
New-Item -ItemType Directory -Force algorithms\POP\checkpoints | Out-Null
Copy-Item .\diffwave-ljspeech-22kHz-1000578.pt algorithms\Mel_Shield\Mel_shield1.0\MelShield\models
Copy-Item .\pretrained_ljs.pth algorithms\POP\checkpoints
```

校验 SHA256（应与上表一致）：

```powershell
Get-FileHash -Algorithm SHA256 algorithms\Mel_Shield\Mel_shield1.0\MelShield\models\diffwave-ljspeech-22kHz-1000578.pt
Get-FileHash -Algorithm SHA256 algorithms\POP\checkpoints\pretrained_ljs.pth
```

- AWARE：无预训练权重；每次保护任务在服务端任务目录保存约 7 MB 的 `detector.pt`。
- 备用来源：DiffWave 可用 `speech-archives/diffwave` 仓库同名文件；POP 权重原始 Google Drive 单文件 ID 为 `1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT`（国内访问可能不稳定，优先使用上面的网盘打包）。

前端依赖：在仓库根目录执行 `npm install`（Node.js 22+ LTS）。

## 6. 启动与运行

**1）启动算法服务**（接口地址 `http://127.0.0.1:8000`）：

```powershell
cd algorithms\app
..\Mel_Shield\Mel_shield1.0\MelShield\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

预期输出包含 `Uvicorn running on http://127.0.0.1:8000`；访问 `http://127.0.0.1:8000/api/health` 应返回 `"status": "ok"` 且 `missing_weights` 为空（缺权重时会给出缺失路径，页面不会假装成功）。三份方法配置的 `adapter.endpoint` 已指向本服务的 `http://127.0.0.1:8000/api/process/melshield`、`/api/process/pop`、`/api/process/aware`；若改端口，请同步修改三份配置。

**2）启动标准前端**（新终端，在仓库根目录）：

```bash
npm install
npm run dev
```

打开终端打印的地址（默认 `http://127.0.0.1:5173`），在“方法集合”可搜索/筛选到本组三个方法，详情页为 `#/methods/group_xx_melshield`、`#/methods/group_xx_pop`、`#/methods/group_xx_aware`。方法配置文件：[group_xx_melshield.json](public/methods/group_xx_melshield.json)、[group_xx_pop.json](public/methods/group_xx_pop.json)、[group_xx_aware.json](public/methods/group_xx_aware.json)。

**3）第一次运行**（以 MelShield 为例）：

1. 进入“MelShield：Mel 域扩频语音水印”详情页，页面下方工作台展示“输入素材 / 方法参数”。
2. 点击“用样例试一试”（载入 `public/samples/group_xx_melshield/input.wav` 与样例参数），或手动上传该文件；参数保持默认 `alpha=0.02, key=1234, freq_start=20, freq_end=55, seed=1234`，`bits` 留空。
3. 点击“开始处理”，等待约 5 秒（POP 约 8–21 秒，AWARE 约 15–30 秒；首次调用含模型加载更慢）。
4. 结果区出现“添加 MelShield 水印后的语音”（可试听、点“下载结果”）与“处理报告（JSON）”（可打开、下载），结果顶部的消息为 `MelShield 处理完成：比特错误 0/32，PESQ ...`；“下载参数记录”可保存本次方法 ID、版本、输入文件名与参数。

**4）结果位置与清理**：

- 服务端任务目录为 `algorithms/app/data/jobs/<job_id>/`（可用环境变量 `APP_DATA_DIR` 改位置），包含输入、`original.wav`、`watermarked.wav`、`result.json` 及中间文件（MelShield 的 `clean_mel.npy`、AWARE 的 `detector.pt` 等）；前端通过 `GET /api/jobs/<job_id>/audio/watermarked` 播放/下载音频，通过 `GET /api/jobs/<job_id>/report` 打开报告。
- 服务启动时及每次处理前自动清理超过 24 小时的任务目录；停止服务后也可直接删除 `algorithms/app/data/jobs` 下的任务目录。
- “清空本页”只重置浏览器端素材、参数与结果状态，不删除服务端任务目录；“取消等待”只中断浏览器请求，已开始的推理会在服务端继续完成并占用 GPU 锁直到结束。
- 本组原演示平台仍随算法服务提供（`http://127.0.0.1:8000/`），可完成“保护 → 回传验证”闭环；三篇基线的离线运行命令见其各自 README（[MelShield](algorithms/Mel_Shield/Mel_shield1.0/MelShield/README.md)、[POP](algorithms/POP/README.md)、[AWARE](algorithms/aware/README.md)）。

## 7. 样例与实际结果

三组样例均使用同一段公开展示权限的 LJSpeech 录音 `LJ001-0001.wav`（9.66 秒，英文女声，22,050 Hz 单声道），输出由本组算法服务真实推理生成，参数与各方法配置 `examples[].parameters` 一致，可在页面用“用样例试一试”复现。

| 样例 | 输入链接 | 输出链接 | 复现参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| MelShield 9.66 秒英文语音 | [input.wav](public/samples/group_xx_melshield/input.wav) | [output.wav](public/samples/group_xx_melshield/output.wav) | `alpha=0.02, key=1234, freq_start=20, freq_end=55, bits` 留空, `seed=1234` | 22.05 kHz 重合成；32 位载荷 `11100100001010101110100111111111` 非盲解码 0/32 错；PESQ 3.604、STOI 0.9636（相对原始输入，含 DiffWave 声码器失真） |
| POP 9.66 秒英文语音 | [input.wav](public/samples/group_xx_pop/input.wav) | [output.wav](public/samples/group_xx_pop/output.wav) | `epsilon=0.031, mode=POP, steps=200` | 仅首段 8192 采样点被扰动；代理 VITS Mel 重构损失 0.4885 → 0.3058（↓37.4%），扰动 L∞ 0.031、SNR 24.9 dB，PESQ 3.857、STOI 0.993；回传同一音频验证仍判定检测到保护扰动 |
| AWARE 9.66 秒英文语音 | [input.wav](public/samples/group_xx_aware/input.wav) | [output.wav](public/samples/group_xx_aware/output.wav) | `bits` 留空（20 位）, `seed=1234` | 16 kHz 单声道；盲检载荷 `11100100001010101110` 0/20 错、检测置信度 0.9994，PESQ 4.313、STOI 0.9847；未嵌入原始音频经同一检测器接近随机错误 |

补充说明：输出样例文件即上表 `output.wav`；每次处理的 JSON 报告含更完整的指标（见第 4 节），由前端结果区“处理报告（JSON）”提供。实测耗时随笔记本 GPU 功耗状态波动：MelShield 约 5 秒，POP 约 8–21 秒（服务重启后首次调用约 24 秒），AWARE 约 15–30 秒（个别降频时段实测可达 140 秒）。

## 8. 验证与已知限制

**实际执行过的测试与结果**

- 标准前端（仓库根目录）：`npm test` 6 项测试全部通过；`npm run build` 构建成功；三份本组方法配置均通过 `validateManifest` 校验、默认参数通过 `validateParameters` 校验、样例路径均可访问。
- 算法服务（`cd algorithms/app && python -m pytest tests`）：12 项测试全部通过，其中新增 3 项覆盖 `/api/process/{method}` 契约（成功响应字段与 artifact 类型、参数与文件名传递、结果音频与报告可下载、CORS 响应与预检、缺文件/坏 JSON/未知方法/method_id 不一致/非法后缀/超大文件/适配器 400 与 503 错误映射），适配器打桩，不占 GPU。
- 真实推理验证：使用真实适配器经 `POST /api/process/{method}` 处理同一段样例音频，三个方法均返回 200 与 `audio` + `json` 两个 artifact，音频与报告均可下载；MelShield 比特错误 0/32、AWARE 比特错误 0/20，指标与第 7 节样例一致（POP 与 AWARE 含随机采样，重建损失、PESQ 在小数位内略有波动，记录于[三方法对接与验收清单](algorithms/docs/三方法对接与验收清单.md)）。
- 未执行整页浏览器截图的视觉回归；页面正确性依据契约测试、构建与接口联调判断。

**接口可用性与运行条件**

- 接口当前在本机可用，需先按第 6 节启动算法服务（默认 `127.0.0.1:8000`）并准备第 5 节权重；未部署公网服务，公开 Fork 中不包含权重。前端与算法服务通过 CORS 跨域通信（允许任意来源、`GET/POST/OPTIONS`，不使用 Cookie/凭据）。
- 接口为同步模式：单次请求等待推理完成（约 5–30 秒，AWARE 较慢）；三个方法共用一把 GPU 锁，并发请求会排队，排队超时（MelShield/POP 180 秒、AWARE 300 秒）返回 503 `推理队列繁忙，请稍后重试`。

**已知限制**

- MelShield 为**非盲**水印：解码需要保护时保存的干净 Mel 与同一密钥，不能仅凭音频盲检；页面 PESQ≈3.6 是对原始输入的总失真（主要来自 DiffWave 重合成，水印自身约 4.25）；强噪声下需把 `alpha` 提高到 ≥0.05 才能保持低比特错误。
- POP **不携带载荷**，验证时比较代理 Mel 重构损失的下降来判断保护是否仍在；仅扰动首段 8192 采样点，ESP 整段模式很慢且音质代价大；强压缩、重录或重采样可能洗掉扰动。
- AWARE 的检测器随机初始化后冻结，换 `seed` 等于换检测器，载荷需用相同 `seed` 生成与检测；耗时明显长于另两个方法。
- 取消等待不会中止服务端已开始的推理；任务目录 24 小时后自动清理，需要保留的结果请及时下载；未包含算法级改进。

## 9. 附加文档

- [算法代码说明：目录结构、相对 baseline 改动、标准前端接口摘要](algorithms/README.md)
- [环境与权重说明：已验证环境、依赖安装、权重来源与 SHA256、清理方式](docs/环境与权重说明.md)
- [三方法对接与验收清单：实现状态、指标记录、与论文的已知差异、验收步骤](algorithms/docs/三方法对接与验收清单.md)
- 平台原始文档（保留供参考）：[使用说明](docs/使用说明.md)、[算法接入规范](docs/算法接入规范.md)、[算法提交指南](docs/算法提交指南.md)、[小组 README 模板](docs/小组README模板.md)、[接入自查清单](docs/接入自查清单.md)
- 基线说明文档：[MelShield README](algorithms/Mel_Shield/README.md)、[POP README](algorithms/POP/README.md)、[AWARE README](algorithms/aware/README.md)
- 算法代码：[统一服务 app/](algorithms/app/server.py)、[MelShield 适配器](algorithms/app/adapters/melshield.py)、[POP 适配器](algorithms/app/adapters/pop.py)、[AWARE 适配器](algorithms/app/adapters/aware.py)、[POP 代理实现](algorithms/POP/pop_surrogate.py)
- 方法配置：[group_xx_melshield.json](public/methods/group_xx_melshield.json)、[group_xx_pop.json](public/methods/group_xx_pop.json)、[group_xx_aware.json](public/methods/group_xx_aware.json)；样例目录：[group_xx_melshield](public/samples/group_xx_melshield/)、[group_xx_pop](public/samples/group_xx_pop/)、[group_xx_aware](public/samples/group_xx_aware/)
