# 第A064组：基于 VoiceTect 的语音保护

> 本文件是本组提交分支的根目录说明，已按[小组 README 模板](docs/小组README模板.md)重写，替换平台原始 README。运行步骤、验证结果与已知限制均按实际完成情况填写。

## 1. 小组与项目

| 信息 | 本组填写                                                  |
| --- |-------------------------------------------------------|
| 组号 | 第A064组                                                |
| 选题名称 | 基于 VoiceTect 的语音保护                                    |
| 成员 | 肖一达（[YidaXiao33](https://github.com/YidaXiao33)）— 论文复现、算法服务化、平台接入、双机部署 |
| 方法 ID | `group_a064_voicetect`                                |
| 本组仓库与提交分支 | [YidaXiao33/algorithm_research_frontend](https://github.com/YidaXiao33/algorithm_research_frontend)，提交分支 [group_a064_submission](https://github.com/YidaXiao33/algorithm_research_frontend/tree/group_a064_submission) |

本组复现并工程化论文 **Prosody Disruptor for Voice Protection Against Unauthorized Speech Synthesis** 提出的轻量语音防护方法（内部称 VoiceTect）。它要解决的问题是：一条公开的语音（播客、网课、会议录音）可以被低成本拿去微调神经语音合成模型，克隆出说话人音色。方法不加密、不攻击分类器，而是**在波形上加入人耳基本听不出的 L∞ 受限扰动**，专门破坏韵律线索——音高置信度与帧级能量起伏——让下游 TTS 在说话人自适应阶段拿不到可靠的韵律监督信号。

适用素材：任意采样率的**单声道**语音，服务内部统一重采样到 16 kHz；建议时长 1–30 秒；支持 WAV/FLAC/OGG/MP3，单文件 ≤20 MB。

目标效果：扰动 SNR 保持 25–35 dB（听感基本不变），而 CREPE 音高置信度与有话帧占比显著下降。本组实测：置信度 0.723 → 0.553、有话帧 74.1% → 30.5%、SNR 29.3 dB。

## 2. 论文与代码来源

- **论文**：Seoyoung Park, An Thien Nguyen, Thien-Phuc Doan, Souhwan Jung. *Prosody Disruptor for Voice Protection Against Unauthorized Speech Synthesis*. IEEE Access, 2026. DOI: [10.1109/ACCESS.2026.3688217](https://doi.org/10.1109/ACCESS.2026.3688217)。论文核心主张：只用一个**权重冻结的音高跟踪器**同时驱动"音高置信度损失 + 能量方差损失"，不需要代理 TTS 模型、不需要文本转录，因此比依赖多辅助模型的方案轻量（论文报告约 4 倍加速）。
- **使用的 baseline / 开源项目**：
  - `torchcrepe` 0.0.24 —— CREPE 音高跟踪的 PyTorch 实现，MIT 许可证，本组用作唯一的可微音高模型（`torchcrepe/assets/full.pth`，84.9 MB，**随包分发**，无需联网下载权重）。
  - CREPE 原始论文：J. W. Kim, J. Salamon, P. Li, J. P. Bello. *CREPE: A Convolutional Representation for Pitch Estimation*. ICASSP 2018.
  - `torch` 2.3.1 + `torchaudio` 2.3.1（内置 CUDA 12.1 runtime）、`numpy` 1.26.4、`soundfile`、`fastapi`。
- **本组算法代码**：本分支 [`algorithms/group_a064_voicetect/`](algorithms/group_a064_voicetect/)，版本 `1.0.0`（与[方法配置](public/methods/group_a064_voicetect.json)的 `version` 一致）。代码是按论文描述自行移植的实现，**未使用论文作者发布的源码**。
- **许可证与引用**：复现实现随本仓库提交；`torchcrepe` 按其 MIT 许可证使用，其 LICENSE 随 pip 包分发。引用本方法请引用上述 IEEE Access 论文。

## 3. 本组实现内容

论文只给出方法层面的描述，本组完成的是"从 notebook 到可对外服务"的整段工程：算法移植、数值稳定化、服务化、平台接入与双机公网部署。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 论文三损失复现（音高置信度 / 有话帧能量方差 / 多尺度 STFT 谱偏差） | 已完成 | [`core.py`](algorithms/group_a064_voicetect/core.py) 的 `pitch_disruption_loss`、`energy_variance_loss`、`multiscale_stft_loss`；`selftest.py` 复现论文指标 |
| L∞ 投影 PGD（ε=8/255，取值域 [0,1]，Adam，100 迭代） | 已完成 | `core.py::VoiceTect.protect`；`report.json` 中 `max_delta` 恒 ≤ ε |
| 冻结 CREPE 复用 + 单例引擎（每次调用只换超参，不重载权重） | 已完成（本组工程改动） | `core.py::VoiceTectEngine`，内部线程锁串行；用 `dataclasses.replace` 切换 ε / iters / λ |
| **分块形状恒定**：把音频尾部补零到 `chunk_frames × hop` 的整数块，使每个分块恒为 `[401,1024]` | 已完成（本组工程改动，关键提速） | `core.py::CrepePitchConfidence`；未做时 cuDNN 每迭代重新启发式调优约 3 s，做后 0.25 s，**约 12 倍** |
| 服务化：`POST /process`、`GET /health`、`/files` 结果目录 | 已完成 | [`main.py`](algorithms/group_a064_voicetect/main.py)；成功返回 `{message, artifacts[]}`，失败返回非 2xx + `{"error": ...}` |
| 平台契约适配（multipart + `parameters` JSON 字符串 + 结果 URL 推导） | 已完成 | `main.py::artifact_url` 用 `X-Forwarded-Proto/Host` + `PUBLIC_PATH_PREFIX` 拼公网地址 |
| 单卡排队保护（`Semaphore(1)`，队列超时 600 s 返回 503） | 已完成 | `main.py`；T4 上并发两条时第二条排队 |
| 结果生命周期（默认 24 h 自动清理 + 后台定时任务） | 已完成 | `main.py::purge_expired`，每 30 分钟一次 |
| 平台方法配置与样例登记 | 已完成 | [`public/methods/group_a064_voicetect.json`](public/methods/group_a064_voicetect.json)、[`index.json`](public/methods/index.json)、[样例目录](public/samples/group_a064_voicetect/) |
| 双机公网部署（门面机 Nginx + GPU 机内网推理） | 已完成 | [`deploy/`](algorithms/group_a064_voicetect/deploy/)、[DEPLOY.md](algorithms/group_a064_voicetect/deploy/DEPLOY.md)；实测见第 8 节 |
| 下游 TTS 微调与 FAR / NISQA-MOS 评测 | 未完成 | 本组只做到"保护音频 + 客观指标"，未训练下游 TTS 验证克隆效果 |
| 强后处理鲁棒性（重采样、量化、语音增强后再攻击） | 未完成 | 未评测 |

**本组对 baseline 的实质改动**只有两处，都在工程层：分块形状恒定（提速 12 倍）、引擎单例 + 超参热替换（避免每次请求重载 85 MB 权重）。算法本体（三项损失、ε、迭代数、优化器）与论文一致。

本组新增的目录结构：

```text
algorithms/group_a064_voicetect/   算法代码（core.py / main.py / selftest.py / requirements.txt）
  └── deploy/                      systemd 单元、Nginx 站点、两台机器的安装脚本、DEPLOY.md
public/methods/group_a064_voicetect.json   方法配置
public/samples/group_a064_voicetect/       输入、输出样例
```

## 4. 输入、输出与参数

单素材方法，只需要一条语音。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_audio` | 音频：WAV / FLAC / OGG / MP3 | 是 | 单声道；≤20 MB（平台 `max_mb`），服务另限 ≤30 秒；多声道会被混为单声道，非 16 kHz 会被重采样 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `epsilon_255` | 整数 | 默认 `8`，范围 1–16 | 扰动预算 ε（单位 1/255，即以音频 [0,1] 取值域计）。论文用 8（满量程 3.1%）。越大防护越强、听感风险越大 |
| `iters` | 整数 | 默认 `100`，范围 1–300 | PGD 迭代步数。100 是论文设置，T4 上约 35 s；**降到 10–30 会明显失效**，实测 10 迭代时音高置信度不降反升 |
| `lambda_stft` | 小数 | 默认 `0.2`，范围 0–2，步长 0.05 | 多尺度谱偏差损失的权重，约束"听不出来"。越大越不可闻，防护强度略降 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `protected.wav`（`<原名>_protected.wav`） | WAV，16 kHz 单声道 16-bit PCM | 保护后的语音，可直接播放/下载 |
| `report.json` | JSON | 完整客观指标与运行信息：`snr_db`（扰动信噪比）、`lsd_db`（对数谱距离）、`conf_before/conf_after`（CREPE 音高置信度）、`voiced_before/voiced_after`（有话帧占比）、`max_delta`（实际最大扰动幅度）、`iter_sec`、`device_name`、输入参数快照 |
| 响应 `message` | 文本 | 一句话结论，如"音高置信度 0.723 → 0.553，有话帧占比 74.1% → 30.5%，扰动 SNR 29.3 dB，用时 34.5 s" |

`conf_delta` 为正表示置信度下降（= `conf_before - conf_after`），与复现 notebook 的口径一致。

## 5. 环境与安装

- **服务端实测环境**：Ubuntu 22.04.2 LTS / Python 3.10.12 / torch 2.3.1+cu121 / torchaudio 2.3.1 / torchcrepe 0.0.24 / numpy 1.26.4 / fastapi 0.119.1 / soundfile 0.14.0 / uvicorn（`[standard]`）。
- **GPU**：NVIDIA Tesla T4 15 GB，驱动 535.161.08（CUDA 12.2），运行时显存占用约 **3.3 GB**（CREPE full 权重 + 激活）。**不需要安装 `nvidia-cuda-toolkit`**，PyTorch wheel 自带 CUDA runtime。
- **本机复现环境**（开发/自检）：Windows + RTX 4060 Laptop 8 GB + torch 2.6.0+cu126；纯 CPU 也能跑，但慢一个数量级。
- **依赖文件**：[`requirements.txt`](algorithms/group_a064_voicetect/requirements.txt)。其中 `numpy==1.26.4` 是硬约束：torch 2.3.1 的 wheel 按 NumPy 1.x ABI 编译，装 numpy 2.x 会 `import torch` 直接失败。
- **权重**：无需手动下载。`torchcrepe` 的 `assets/full.pth`（84.9 MB）随 pip 包分发，位于 `site-packages/torchcrepe/assets/`。

安装命令（GPU 机，以 `/opt/voicetect` 为例）：

```bash
sudo apt-get install -y python3-venv        # 若尚未安装
python3 -m venv /opt/voicetect/venv
/opt/voicetect/venv/bin/pip install -U pip
/opt/voicetect/venv/bin/pip install -r algorithms/group_a064_voicetect/requirements.txt
```

国内网络建议先写 `/etc/pip.conf` 指向镜像源（`index-url=https://pypi.tuna.tsinghua.edu.cn/simple`、`timeout=120`、`retries=10`）。

## 6. 启动与运行

### 6.1 启动算法服务

```bash
# 方式一：前台试跑，先确认环境没问题
cd algorithms/group_a064_voicetect
/opt/voicetect/venv/bin/python selftest.py ../../public/samples/group_a064_voicetect/input.wav --iters 10
# 首次会先预热（T4 约 79 s、4060 Laptop 约 44 s），之后单条 10 迭代约 4–7 s

# 方式二：起 HTTP 服务
/opt/voicetect/venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
curl -s http://127.0.0.1:8000/health
```

**必须单 worker**：启动时要预热 CREPE，多 worker 会各自加载权重、重复占显存。

持久化用 systemd，单元文件见 [`deploy/voicetect.service`](algorithms/group_a064_voicetect/deploy/voicetect.service)，环境变量见 [`.env.example`](algorithms/group_a064_voicetect/.env.example)：

```bash
cd algorithms/group_a064_voicetect
sudo install -m 644 deploy/voicetect.service /etc/systemd/system/voicetect.service
sudo systemctl daemon-reload && sudo systemctl enable --now voicetect
journalctl -u voicetect -n 50 --no-pager
```

接口地址由方法配置的 `adapter.endpoint` 决定，当前为 `http://119.3.178.132/api/process`：门面机 Nginx 把 `/api/` 反代到 GPU 机 8000，配置见 [`deploy/nginx-voicetect.conf`](algorithms/group_a064_voicetect/deploy/nginx-voicetect.conf)。备案与证书就绪后改为 `https://24dpz.com/api/process`。

### 6.2 启动前端并找到本组方法

```bash
npm install
npm run dev          # 开发：浏览器打开终端打印的地址
# 或
npm run build && npm run preview
```

在"方法集合"里搜 `语音` 或筛"主动防御"，卡片名为**韵律扰动语音防护**，详情页会显示保护前后两个音频样例。

### 6.3 第一次运行

用样例 `public/samples/group_a064_voicetect/input.wav`（LJSpeech 公开语料，单说话人，6.42 s），参数保持默认 `epsilon_255=8, iters=100, lambda_stft=0.2`，点"用样例试一试"后提交。T4 上约 35 s 返回；只想验证链路可把 `iters` 改成 10（约 4 s，但防护效果不成立）。

### 6.4 结果在哪、怎么清理

- 结果落在服务端 `RESULTS_DIR`（默认 `/opt/voicetect/results/<task_id>/`），通过 `/files/<task_id>/...` 对外，响应里的 `artifacts[].url` 就是可直接下载的地址。
- 页面直接点结果卡片预览/下载；**结果保留 24 小时**，服务每 30 分钟清理一次过期目录。
- 手动清理：`rm -rf /opt/voicetect/results/*`（`_incoming/` 是上传临时目录，可一并删）。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| LJ001-0019 保护前后 | [`input.wav`](public/samples/group_a064_voicetect/input.wav)（282 982 B，22.05 kHz，6.42 s） | [`output.wav`](public/samples/group_a064_voicetect/output.wav)（205 352 B，16 kHz） | `ε=8/255, iters=100, λ_stft=0.2` | 播放对比几乎听不出差别；`report.json` 里置信度 0.723 → 0.553、有话帧 74.1% → 30.5%、SNR 29.27 dB、LSD 2.18 dB。重点看**置信度与有话帧的下降来自细粒度韵律被扰乱，而不是整体加噪** |

同一输入在不同迭代数下的实测（Tesla T4）：

| iters | 耗时 | SNR | LSD | 置信度 | 有话帧 |
| --- | --- | --- | --- | --- | --- |
| 10 | 3.9 s | 43.35 dB | 0.52 dB | 0.723 → 0.738（**未下降**） | 74.1% → 57.9% |
| 100 | 34.6 s | 29.27 dB | 2.18 dB | 0.723 → 0.553 | 74.1% → 30.5% |

这张表是特意保留的负面结果：**迭代数不足时防护不成立**，因此平台默认值固定为论文的 100，不要把 `iters` 调小当作"加速模式"。

## 8. 验证与已知限制

**实际执行过的测试**

- `npm test`：6/6 通过（接口契约、上传类型与大小校验、内置方法处理、外部算法收发）。
- `npm run build`：成功，`dist` 15 个文件 1.11 MB。
- 方法配置用平台自身 `validateManifest` / `validateParameters` 复核通过（id 正则、category、MIME 与 kind 前缀、参数区间、样例 `src` 可解析）。
- 算法端到端：本地 4060 与云端 T4 各跑通 10 / 100 迭代，指标与论文复现记录一致（SNR 29.7→29.27 dB、LSD 2.1→2.18 dB、置信度 0.565→0.553、有话帧 29.1%→30.5%）。
- 公网链路实测：`GET /` 200、`GET /api/health` 200（`Tesla T4`）、`POST /api/process` 100 迭代 200 / 34.6 s、结果音频 200（205 352 B，`audio/x-wav`）、`report.json` 200、把 PNG 当音频上传返回 **415 + `{"error": ...}`**。

**接口当前是否可用**：可用，`http://119.3.178.132/api/process`（IP 直连；域名 `24dpz.com` 备案未完成，暂不可用）。GPU 机为**按需计费**，非演示时段会关机，届时接口不可用，页面上的方法卡片仍可浏览样例。

**已知问题与未验证部分**

1. 备案未通过：域名已实名、A 记录已指向 EIP，但未备案，因此当前只能 IP 访问，且**没有 HTTPS**。
2. 单卡串行：`Semaphore(1)`，一条 100 迭代约 35 s，两人同时提交时后者排队；排队超 600 s 返回 `503 + {"error": ...}`。
3. 保护强度依赖迭代数（见第 7 节），低迭代配置不具防护意义。
4. 只覆盖"保护"这一半：没有下游 TTS 微调与 FAR / NISQA-MOS 评测，也没有对抗强后处理的鲁棒性实验。
5. **取消请求不会中断已开始的计算**：请求断开后，正在跑的那条仍会算完并落盘（未做取消传播），随后按 24 小时清理；仍在排队的请求断开则不再执行。
6. 输入按单声道处理（多声道会被混为单声道），超过 30 s 直接拒绝，而不是分段处理。

## 9. 附加文档

- [平台使用说明](docs/使用说明.md)
- [算法接入规范](docs/算法接入规范.md)
- [算法提交指南](docs/算法提交指南.md)
- [接入自查清单](docs/接入自查清单.md)
- [小组 README 模板](docs/小组README模板.md)
- [算法代码说明与目录结构](algorithms/group_a064_voicetect/README.md)
- [双机部署手册（DEPLOY.md）](algorithms/group_a064_voicetect/deploy/DEPLOY.md)
- 部署件：[Nginx 站点配置](algorithms/group_a064_voicetect/deploy/nginx-voicetect.conf)、[systemd 单元](algorithms/group_a064_voicetect/deploy/voicetect.service)、[GPU 机安装脚本](algorithms/group_a064_voicetect/deploy/install_gpu.sh)、[门面机安装脚本](algorithms/group_a064_voicetect/deploy/install_gate.sh)
- [方法配置](public/methods/group_a064_voicetect.json)、[样例目录](public/samples/group_a064_voicetect/)
