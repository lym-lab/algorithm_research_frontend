# 第A006组：SpeechSig —— SecureSpectra 语音签名

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A006 组 |
| 选题名称 | SpeechSig：基于 SecureSpectra 的语音频谱签名与签名响应评分 |
| 成员 | 零兆媛（GitHub：Anyakwi），负责全部工作 |
| 方法 ID | `secure_spectra` |
| 本组仓库与提交分支 | [Anyakwi/algorithm_research_frontend](https://github.com/Anyakwi/algorithm_research_frontend)，分支 `group_a006_submission`（基于课程公共仓库 `main` 的 `bc0f399`） |

本组复现 INTERSPEECH 2024 论文 SecureSpectra 的 LibriSpeech 签名网络与验证网络：输入一段 WAV 音频，程序取其前 5.44 秒并转换为梅尔频谱，由 SignatureNet 生成带签名的频谱，再近似重建为可播放的 WAV；VerifierNet 对原始频谱、签名频谱和重建音频输出签名响应评分。适合课程演示与实验，评分未经校准，不能解释为声音被克隆的概率，也不能替代论文中的攻击实验与差分隐私训练。

## 2. 论文与代码来源

- 论文：Oguzhan Baser, Kaan Kale, Sandeep P. Chinchali. *SecureSpectra: Safeguarding Digital Identity from Deep Fake Threats via Intelligent Signatures*. INTERSPEECH 2024。论文链接：<https://arxiv.org/abs/2407.00913>，DOI：<https://doi.org/10.21437/Interspeech.2024-2349>。
- baseline 作者代码：<https://github.com/UTAustin-SwarmLab/SecureSpectra>，本组基于 `main` 分支提交 [`c44b34d3bf2e9e41bd44789114f42694c9551b09`](https://github.com/UTAustin-SwarmLab/SecureSpectra/commit/c44b34d3bf2e9e41bd44789114f42694c9551b09)。
- 本组算法代码：[`algorithms/secure_spectra/`](algorithms/secure_spectra/)，说明见[算法代码说明](algorithms/secure_spectra/README.md)；部署说明见[华为云部署文档](algorithms/secure_spectra/DEPLOY-HUAWEI.md)。
- 模型源码：`SecureSpectra-main/libri_experiments/models.py` 与 `utilities.py`，来源与版本见[模型源码说明](algorithms/secure_spectra/SecureSpectra-main/README.md)。
- 许可证：作者项目采用 [CC BY-NC 4.0](https://github.com/UTAustin-SwarmLab/SecureSpectra/blob/main/LICENSE)，本组修改与文档同样仅限非商业课程学习使用，详见 [LICENSE](algorithms/secure_spectra/LICENSE)。论文与作者仓库的署名归原作者所有。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| LibriSpeech SignatureNet / VerifierNet 加载与 CPU 推理 | 已完成 | `algorithms/secure_spectra/infer.py`、`service.py`；已用样例音频实测 |
| 作者代码 CUDA 写死问题的 CPU 适配 | 已完成 | `infer.py` 替换 `replicate_and_concat`，在输入设备生成固定 32 位交替消息；线上服务验证通过 |
| 分块 `mel_to_stft` 与 Griffin-Lim 频谱反演 | 已完成 | `service.py` 中每 4 帧分块反演后拼接；签名音频重建成功 |
| FastAPI `/health`、`/process` 与结果文件访问 | 已完成 | `service.py`；华为云 Nginx + systemd 部署，线上实测 200 |
| 课程前端方法配置、索引与样例 | 已完成 | `public/methods/secure_spectra.json`、`public/methods/index.json`、`public/samples/secure_spectra/` |
| 华为云部署与公网演示 | 已完成 | Ubuntu 22.04、2 vCPU、4 GB RAM、PyTorch CPU + FastAPI + Uvicorn + Nginx；<http://121.36.84.193/health> |
| 论文全部攻击实验与差分隐私训练 | 未完成 | 未复现，本报告不虚构相关实验数据 |
| 阈值标定与签名有效性判定 | 未完成 | `verify` 仅输出签名响应评分，未标定阈值，不输出“签名有效/无效” |

## 4. 输入、输出与参数

输入为单个 WAV 文件：支持 8–96 kHz、单声道或双声道、时长不超过 30 秒、大小不超过 10 MB；服务实际只处理前 5.44 秒（130,560 个 24 kHz 采样点），不足部分补零。处理时统一转为单声道。上传文件名仅作为元数据读取，不参与路径拼接。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，WAV（`audio/wav`、`audio/x-wav`） | 是 | ≤ 10 MB、≤ 30 秒；实际处理前 5.44 秒 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | 下拉选择：`sign` / `verify` | 默认 `sign` | `sign` 生成签名频谱并重建 WAV，返回音频和 JSON 报告；`verify` 只计算输入频谱的签名响应评分并返回 JSON 报告 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 签名音频（`mode=sign`） | WAV | 签名频谱经分块 `mel_to_stft` 与 Griffin-Lim 重建得到的 24 kHz 单声道音频 |
| 签名评分报告 | JSON | 记录模式、输入频谱评分，以及 `sign` 模式下的签名频谱评分和重建 WAV 评分；评分均未经校准 |

结果文件保存在服务器 `results/<随机任务 ID>/` 下，默认保留 1 小时，并在下一次请求时清理过期目录；重启服务或容器重建后文件可能丢失。服务使用单许可信号量，同一时刻只处理一个请求，第二个请求会返回 429。客户端取消请求不会强制终止已开始的计算；单请求约 2 秒。

## 5. 环境与安装

- 已验证环境：华为云 ECS、Ubuntu 22.04、2 vCPU、4 GB RAM；Python 3.12；PyTorch 2.2.2 CPU 版；FastAPI 0.115.12、Uvicorn 0.34.2、librosa 0.10.2.post1、soundfile 0.14.0、numpy 1.26.4、scipy 1.14.1。前端开发使用 Node.js 22+ 与 npm。
- 本机代码整理环境：macOS（arm64）、Python 3.12、Node.js 与 npm；本机未安装 PyTorch，因此本地仅执行 Python 语法检查和前端测试，推理结果来自华为云服务。
- 依赖文件：[algorithms/secure_spectra/requirements.txt](algorithms/secure_spectra/requirements.txt)。前端依赖见 [package.json](package.json)，提交时包含 `package-lock.json`。
- 权重文件不随仓库提交：`best_model_sign_libri.pt`（1,922,346 字节）与 `best_model_verify_libri.pt`（1,598,418 字节）需从作者官方仓库下载，放到 `algorithms/secure_spectra/SecureSpectra-main/libri_experiments/`。

安装步骤：

```bash
cd algorithms/secure_spectra
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_weights.py
```

`download_weights.py` 会从作者官方仓库下载权重并校验 SHA-256；Linux/macOS 也可以使用 `bash download_weights.sh`。Windows 激活虚拟环境使用 `.venv\Scripts\activate`。若不使用 CPU 专用源，可按本机平台安装 PyTorch 2.2.2。

## 6. 启动与运行

### 6.1 启动算法服务

在 `algorithms/secure_spectra/` 目录下：

```bash
source .venv/bin/activate
uvicorn service:app --host 127.0.0.1 --port 8000
```

启动后访问 <http://127.0.0.1:8000/health>，应返回 `{"status":"ok","device":"cpu","method":"secure_spectra"}`。服务默认把结果写入 `algorithms/secure_spectra/results/`，可通过环境变量 `OUTPUT_DIR` 修改。`service.py` 会校验方法 ID 必须为 `secure_spectra`。

离线推理（不启动服务）：

```bash
cd algorithms/secure_spectra
python infer.py ../../public/samples/secure_spectra/original.wav --output outputs
```

输出 `outputs/original.wav`、`outputs/signed.wav` 与 `outputs/mel.npz`。注意 `infer.py` 使用 `librosa.mel_to_audio` 反演，与 `service.py` 的分块反演路径不同，仅用于本地实验参考。

### 6.2 启动前端

在仓库根目录：

```bash
npm install
npm run dev
```

浏览器打开终端提示的地址（默认 <http://127.0.0.1:5173>），在“方法集合”中选择“SecureSpectra 音频签名”，或访问 `#/methods/secure_spectra`。

方法配置文件为 [public/methods/secure_spectra.json](public/methods/secure_spectra.json)，其中 `adapter.endpoint` 默认是华为云演示地址 `http://121.36.84.193/process`。本地联调时，可把它改为 `http://127.0.0.1:8000/process`；也可以在“接入算法”页面导入配置并“登记到本机预览”后使用，无需修改仓库文件。当前演示地址为 HTTP，若前端以 HTTPS 访问，浏览器可能拦截 HTTP 请求，建议改用本地前端或 SSH 隧道联调。

### 6.3 第一次运行

使用样例 `public/samples/secure_spectra/original.wav`，参数 `mode=sign`，点击开始处理。预期返回两个结果：可播放/下载的 `signed.wav` 和包含评分的 `report.json`。也可以切换到 `mode=verify`，此时只返回 JSON 评分报告。结果文件可通过浏览器预览和下载；服务器上的结果保留 1 小时，会在下一次请求时清理，也可手动删除 `results/` 下的任务目录。

## 7. 样例与实际结果

样例音频来自 LibriSpeech 示例 <https://librosa.org/data/audio/5703-47212-0000.ogg>（24 kHz 单声道，5.44 秒）。前端样例文件：

- 输入：[original.wav](public/samples/secure_spectra/original.wav)
- 输出：[signed.wav](public/samples/secure_spectra/signed.wav)
- 输出报告：[report.json](public/samples/secure_spectra/report.json)

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 语音签名示例 | [original.wav](public/samples/secure_spectra/original.wav) | [signed.wav](public/samples/secure_spectra/signed.wav)、[report.json](public/samples/secure_spectra/report.json) | `mode=sign` | 签名频谱评分显著升高，但经 Griffin-Lim 重建为 WAV 后评分明显下降 |

实测结果（华为云演示服务，输入为上述 `original.wav`；`mode=sign`；处理耗时约 2.1 秒）：

| 指标 | 实测值 |
| --- | --- |
| `input_signature_score` | 0.003133646911010146 |
| `signed_mel_score` | 0.9371300339698792 |
| `reconstructed_wav_score` | 0.1425798088312149 |

`mode=verify` 对同一输入只返回 `input_signature_score`，实测为 0.003133646911010146。以上评分是 VerifierNet 的输出，不是克隆概率；`signed.wav` 与 `report.json` 是同一组参数下的实际输出。历史调试过程中曾记录到 `reconstructed_wav_score = 0.14484572410583496`，与本次复测值相差约 0.002，说明重建评分会随运行环境/随机状态略有波动，这里以本次线上复测值为准。

## 8. 验证与已知限制

已完成的验证：

- `npm test`：6 项测试全部通过。
- `npm run build`：Vite 生产构建成功。
- Python 语法检查：`service.py`、`infer.py`、`download_weights.py`、`models.py`、`utilities.py` 均通过 `py_compile`；方法 JSON 与索引 JSON 可正常解析。
- 线上健康检查：<http://121.36.84.193/health> 返回 `{"status":"ok","device":"cpu","method":"secure_spectra"}`。
- 线上推理：分别用 `mode=sign` 与 `mode=verify` 上传 `original.wav`，均返回 HTTP 200；`sign` 返回音频与 JSON 报告，且结果文件可通过 `/files/...` 访问。
- 方法配置与前端契约：`public/methods/secure_spectra.json` 的字段、样例与参数默认值符合接入规范；索引已追加 `secure_spectra.json`。

已知限制：

- 尚未完整复现论文全部攻击实验（语音克隆、去签名等）与差分隐私训练，没有相关实验数据。
- `verify` 模式只计算签名响应评分，没有与基准签名比较，也没有经过标定的阈值，不能判定“签名有效/无效”。
- 签名评分不能直接解释为克隆概率；频谱经分块 `mel_to_stft` 与 Griffin-Lim 重建后评分明显下降，签名音频与原始音频的听感差异未做主观评测。
- 为兼容 CPU，本组使用固定 32 位交替消息 `[1, 0] * 16` 替换作者写死的 CUDA 张量；该消息是兼容性假设，不是经过验证的原始密钥。
- 前端按片段归一化梅尔频谱，与作者训练时的数据归一化方式可能存在差异。
- 服务为单实例 CPU 推理，一次只处理一个请求，结果保留 1 小时且清理依赖后续请求；未做持久化、鉴权和限流，适合受控课程演示，不适合公网长期开放。当前演示地址为 HTTP `http://121.36.84.193`，HTTPS 的 443 端口未开放；若前端页面使用 HTTPS，浏览器会因混合内容拦截对该接口的调用，需改用本地前端或配置 HTTPS 域名。
- `npm audit` 报告 Vite 6.4.3 存在 1 个 critical 漏洞（开发服务器相关，范围 `<=6.4.5`，修复版本 6.4.6）。当前构建与测试通过；`vite` 为 devDependency，不影响生产产物，未使用 `npm audit fix --force` 以免引入破坏性升级，建议在后续课程框架升级时统一处理。
- 本机（macOS）未安装 PyTorch，未在本地重复执行模型推理；推理验证均在已部署的华为云 CPU 环境完成。

## 9. 附加文档

- [算法代码说明](algorithms/secure_spectra/README.md)
- [华为云部署说明](algorithms/secure_spectra/DEPLOY-HUAWEI.md)
- [模型源码与权重说明](algorithms/secure_spectra/SecureSpectra-main/README.md)
- [接口与样例报告](public/samples/secure_spectra/report.json)
- [课程算法提交指南](docs/算法提交指南.md)、[算法接入规范](docs/算法接入规范.md)、[接入自查清单](docs/接入自查清单.md)
