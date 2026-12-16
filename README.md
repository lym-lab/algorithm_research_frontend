# 第 A027 组：ClearMask 语音主动防御

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A027 组 |
| 选题名称 | ClearMask 语音主动防御 |
| 成员 | 黄旭毅（GitHub: [hxy123666](https://github.com/hxy123666)）：论文复现、昇腾 910B 适配、前端接入与文档 |
| 方法 ID | `group_a027_clearmask` |
| 本组仓库与提交分支 | [algorithm_research_frontend @ group_a027_submission](https://github.com/hxy123666/algorithm_research_frontend/tree/group_a027_submission) |

本组复现 ASIA CCS 2025 论文 ClearMask，前端使用它的实时版本 LiveMask：用同一说话人的一段语音校准出
16 个通用频率掩码和一条 30 ms 通用混响，之后每条新语音只做一次掩码 + 混响，不再搜索和
优化。平台上传一条语音并选择校准说话人，几秒内得到保护后的 WAV 和参数报告。

## 2. 论文与代码来源

- 论文：**ClearMask: Noise-Free and Naturalness-Preserving Protection Against Voice Deepfake Attacks**，Wang et al.，ASIA CCS 2025，[arXiv:2508.17660](https://arxiv.org/abs/2508.17660)。
- baseline：论文作者未公开代码，本组按论文 §4、Algorithm 1/2 与公式 (1)–(9) 自行实现。
- 本组算法代码：[hxy123666/ClearMask-Ascend910B](https://github.com/hxy123666/ClearMask-Ascend910B)（main 分支，提交 `0362797`）。本方法用到的入口是 `main_clearmask.py`、`main_livemask.py` 和 `frontend/server.py`。
- 权重：`clearmask_weights.tar.gz`（189.6 MB，含 `pretrained_models/` 六项）：<https://pan.baidu.com/s/1cxxKJtqo3tTWFz5WjDV1ig?pwd=usq1> 提取码：`usq1`。解压到仓库根目录后 `setup_assets.py --check` 应为 322/322。
- 第三方与许可：VCTK（CC BY 4.0）、LibriSpeech（CC BY 4.0）、YourTTS 权重（CC BY-NC-ND 4.0）、DiffVC / AGAIN-VC（MIT）、DeepAFx-ST（MIT）。完整列表见[仓库 README 的「许可」](https://github.com/hxy123666/ClearMask-Ascend910B#许可)。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 三阶段离线保护（掩码 / 风格迁移 / 混响） | 已完成 | `main_clearmask.py`；本机 CPU 全流程 502 s，输出与冻结基线 `corr 1.0000` |
| LiveMask 校准（公式 8/9，240 步 PGD） | 已完成 | `main_livemask.py calibrate`；12 s 校准 CPU 792 s / RTX 4050 61 s |
| LiveMask 应用（掩码 + 30 ms 混响） | 已完成 | `main_livemask.py apply`；5.64 s 语音 CPU 0.97 s |
| 论文 Table 3 / 4 / 6 / 7、Fig 6–8 | 已完成 | `evaluation/runners/`、`exp_workspace/results_tables_plots/`；逐表说明见仓库文档 |
| 昇腾 910B 适配 | 已完成 | `docs/ASCEND.md`；离线三阶段与 LiveMask 均跑通，跨设备 `corr 1.0000 / SNR 85.92 dB` |
| 平台 HTTP 接口 | 已完成 | `frontend/server.py`；页面端到端 1.2 s，输出与样例 `corr 1.000000` |
| 平台方法配置与样例 | 已完成 | 本仓库 `public/methods/group_a027_clearmask.json` 与 `public/samples/group_a027_clearmask/`（10 位说话人各一组输入/输出） |
| PEAQ / SRR / AntiFake / 人耳听测 / Table 5 商业平台 | 未完成 | 缺付费账号或未公开权重 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，WAV / FLAC | 是 | 0.5–20 s，单文件 ≤ 20 MB；任意采样率与声道数，内部降混为单声道并重采样到 48 kHz |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `speaker` | 下拉选择 | 默认 `vctk_p226`，共 10 个选项 | 选择与上传语音同一说话人的校准件（VCTK p226/p263/p292/p305/p341，LibriSpeech 121/777/2300/4992/6313） |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 保护后语音 | WAV（48 kHz） | 应用 16 个频率掩码与 30 ms 通用混响后的语音 |
| 处理报告 | JSON | 频点编号与频率、RIR 长度、输入时长、`apply` 耗时、设备、说明 |

校准件与说话人绑定：选择其他说话人的校准件也能生成结果，但保护强度不在本组验证范围内。

## 5. 环境与安装

- 已验证环境：Windows 11 + Python 3.9.24 + `torch 2.8.0+cpu`（CPU）；RTX 4050（CUDA）；华为昇腾 910B（CANN 8.3.RC1，见 `docs/ASCEND.md`）。
- 依赖文件：[`requirements.txt`](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/requirements.txt)。`torch` / `torchaudio` 按平台单独装；`resemblyzer` 必须 `--no-deps`。
- 权重：见第 2 节，解压到仓库根目录，`pretrained_models/` 与 `main_clearmask.py` 同级。

```powershell
git clone https://github.com/hxy123666/ClearMask-Ascend910B.git
cd ClearMask-Ascend910B

python -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m pip install resemblyzer==0.1.4 --no-deps

# 把 clearmask_weights.tar.gz 放到仓库根目录并解压，然后校验
tar -xzf clearmask_weights.tar.gz
venv\Scripts\python.exe setup_assets.py --check
```

Linux / macOS 把 `venv\Scripts\python.exe` 换成 `venv/bin/python`；缺系统库时
`sudo apt install -y libsndfile1 ffmpeg python3-venv`。前端接入只用到 `frontend/server.py`，
不加载三个代理编码器，所以权重只影响离线复现与评测。

## 6. 启动与运行

**1）启动算法服务**（ClearMask 仓库根目录）：

```powershell
venv\Scripts\python.exe frontend\server.py
```

默认监听 `http://127.0.0.1:8000`，启动时加载 `frontend/states/` 下的 10 份校准件。
设备自动选择（`CLEARMASK_DEVICE`环境变量 > CUDA > 昇腾 NPU > CPU），没有加速卡时使用 CPU。
另开终端自检：

```powershell
venv\Scripts\python.exe frontend\smoke_test.py
```

也可以直接检查 `http://127.0.0.1:8000/health`。接口地址写在方法配置里：
[`public/methods/group_a027_clearmask.json`](public/methods/group_a027_clearmask.json) 的
`adapter.endpoint`，默认 `http://127.0.0.1:8000/process`。

**2）启动前端**（本仓库根目录）：

```bash
npm install
npm run dev
```

浏览器打开终端打印的地址（默认 `http://127.0.0.1:5173`），在「方法集合」里找到
**ClearMask 语音主动防御**。

**3）第一次运行**：在样例区选择一位说话人（默认 VCTK p226），点击「用样例试一试」载入对应输入，
参数会自动切到该说话人，点击「开始处理」。约 1–2 s 后出现「保护后语音」和「处理报告」。

**4）结果位置与清理**：页面可直接试听、下载。服务端文件写在 ClearMask 仓库的
`frontend_outputs/`，默认保留 1 小时，之后在下一次请求时清理；页面「清空本页」只移除
浏览器引用，不删除服务端文件。

## 7. 样例与实际结果

样例覆盖全部 10 位校准说话人，页面顶部可切换；每组输入和输出都使用对应校准件实际生成。

| 样例 | 输入链接 | 输出链接 | 参数 |
| --- | --- | --- | --- |
| VCTK p226 | [input.wav](public/samples/group_a027_clearmask/input.wav) | [output.wav](public/samples/group_a027_clearmask/output.wav) | `speaker=vctk_p226` |
| VCTK p263 | [input_vctk_p263.wav](public/samples/group_a027_clearmask/input_vctk_p263.wav) | [output_vctk_p263.wav](public/samples/group_a027_clearmask/output_vctk_p263.wav) | `speaker=vctk_p263` |
| VCTK p292 | [input_vctk_p292.wav](public/samples/group_a027_clearmask/input_vctk_p292.wav) | [output_vctk_p292.wav](public/samples/group_a027_clearmask/output_vctk_p292.wav) | `speaker=vctk_p292` |
| VCTK p305 | [input_vctk_p305.wav](public/samples/group_a027_clearmask/input_vctk_p305.wav) | [output_vctk_p305.wav](public/samples/group_a027_clearmask/output_vctk_p305.wav) | `speaker=vctk_p305` |
| VCTK p341 | [input_vctk_p341.wav](public/samples/group_a027_clearmask/input_vctk_p341.wav) | [output_vctk_p341.wav](public/samples/group_a027_clearmask/output_vctk_p341.wav) | `speaker=vctk_p341` |
| LibriSpeech 121 | [input_librispeech_121.wav](public/samples/group_a027_clearmask/input_librispeech_121.wav) | [output_librispeech_121.wav](public/samples/group_a027_clearmask/output_librispeech_121.wav) | `speaker=librispeech_121` |
| LibriSpeech 777 | [input_librispeech_777.wav](public/samples/group_a027_clearmask/input_librispeech_777.wav) | [output_librispeech_777.wav](public/samples/group_a027_clearmask/output_librispeech_777.wav) | `speaker=librispeech_777` |
| LibriSpeech 2300 | [input_librispeech_2300.wav](public/samples/group_a027_clearmask/input_librispeech_2300.wav) | [output_librispeech_2300.wav](public/samples/group_a027_clearmask/output_librispeech_2300.wav) | `speaker=librispeech_2300` |
| LibriSpeech 4992 | [input_librispeech_4992.wav](public/samples/group_a027_clearmask/input_librispeech_4992.wav) | [output_librispeech_4992.wav](public/samples/group_a027_clearmask/output_librispeech_4992.wav) | `speaker=librispeech_4992` |
| LibriSpeech 6313 | [input_librispeech_6313.wav](public/samples/group_a027_clearmask/input_librispeech_6313.wav) | [output_librispeech_6313.wav](public/samples/group_a027_clearmask/output_librispeech_6313.wav) | `speaker=librispeech_6313` |

观察重点：语音内容保持不变，音色与混响被改变。输出由 `frontend/server.py` 用对应说话人的
校准件实际处理得到，并非手工制作。输入语音来自 VCTK Corpus 0.92（p226–p341）和
LibriSpeech（121 / 777 / 2300 / 4992 / 6313），均为 CC BY 4.0，仅用于方法展示。

同一条输入上的实测：

| 指标 | 结果 |
| --- | --- |
| 服务返回音频 vs 本仓库样例 | `corr 1.000000` |
| 原始语音 vs 保护后语音的 ECAPA 余弦 | 0.7321 |
| 原始语音 vs 保护后语音的波形 SNR | −1.59 dB（掩码 + 混响本身会大幅改变波形） |
| `POST /process` 服务端耗时 | 0.99 s（FLAC 48 kHz 为 1.33 s） |
| 页面端到端耗时 | 1.2 s |

完整复现数据（Table 3 40 条、Table 4、Table 6/7、Fig 6–8）在 ClearMask 仓库的
`exp_workspace/results_tables_plots/` 与 `docs/livemask_table4.md`。

## 8. 验证与已知限制

- **接口已验证**：`npm test` 6/6 通过、`npm run build` 成功；本机用 Chrome 走通了
  “上传 → 参数 → 结果试听/下载”，也验证了 FLAC 输入和 400/404/422 错误分支。
- **接口目前只在本机可用**：endpoint 是 `http://127.0.0.1:8000`，评审需要先按第 6 节启动
  服务；服务未启动时页面会提示“无法连接算法接口”。没有公网部署。
- **只做 LiveMask 的 apply**：不跑风格迁移与 PGD，所以单条语音约 1 s；离线逐条优化版是
  `main_clearmask.py`。两种模式的差异见仓库 README。
- **说话人绑定**：跨说话人上传能处理，但保护效果只在本组校准过的 10 位说话人上验证过。
- **耗时与并发**：单条 6.8 s 语音 CPU 约 1 s；服务串行处理，多个请求会排队。前端取消等待
  会中断请求，服务端当前请求可能仍会完成并留下结果文件，1 小时后清理。
- **未验证项**：PEAQ、SRR、AntiFake、人耳听测、Table 5 商业平台（ElevenLabs / Play.ht）
  因缺账号或权重未测；论文未公开的超参数按本组设定，见 `configs/config.py`。
- **样例许可**：样例语音来自 VCTK 与 LibriSpeech（CC BY 4.0），仅用于方法展示；不包含用户上传的任务文件。

## 9. 附加文档

- [方法配置](public/methods/group_a027_clearmask.json)
- [样例目录](public/samples/group_a027_clearmask/)
- [ClearMask 仓库 README（安装、权重、结果表）](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/README.md)
- [前端接入说明：接口、字段、错误码、实测](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/docs/frontend.md)
- [昇腾 910B 上机与算子适配](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/docs/ASCEND.md)
- [LiveMask（Table 4）校准口径与重跑方法](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/docs/livemask_table4.md)
- [评测流程与实验状态](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/docs/evaluation_overview.md)
- [数据来源与准备](https://github.com/hxy123666/ClearMask-Ascend910B/blob/main/data/README.md)
- 平台原始说明保留在本仓库 `docs/`：[使用说明](docs/使用说明.md)、[算法接入规范](docs/算法接入规范.md)、[算法提交指南](docs/算法提交指南.md)
