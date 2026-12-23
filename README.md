# 第A045-095-103组：多路神经音频水印、语音匿名化与 AudioShield 语音隐私保护

本仓库为第 A045-095-103 组（杨一诺、赵磊）的课程成果提交，fork 自 `lym-lab/algorithm_research_frontend`（基线 `bc0f399`）。同一小组的三个选题（A045、A095、A103）共用本分支、本 README 与同一个成果 PR，共接入 7 个可真实推理的语音保护方法。各选题的完整说明见 [docs/a045.md](docs/a045.md)、[docs/a095.md](docs/a095.md)、[docs/a103.md](docs/a103.md)。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第A045-095-103组（A045 / A095 / A103 为同组三个选题编号） |
| 选题名称 | A045 多路神经音频水印与自适应路由；A095 语音匿名化（Projected CFG）；A103 AudioShield 语音隐私保护复现 |
| 成员 | 杨一诺（GitHub `qwq624428`）：A045 复现、实验与证据整理、推理服务、平台前端接入与华为云部署验证；A095 复现、formal30 实验与证据整理、推理服务、平台前端接入与华为云部署验证；A103 华为云部署、运行测试与集成核验。赵磊（GitHub `zlflly`）：A103 AudioShield 复现、48 万步重训、推理服务与平台接入。 |
| 方法 ID | `audio_seal`、`perth`、`parallel_ap`、`masknet_at_p`、`patfm`（A045）；`a095_voice_anonymization`（A095）；`audioshield`（A103） |
| 本组仓库与提交分支 | [qwq624428/algorithm_research_frontend · submission](https://github.com/qwq624428/algorithm_research_frontend/tree/submission)（fork 自 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)，基线 `bc0f399`） |

本组三个方法分别面向语音水印、语音匿名化与语音隐私保护，均只使用公开预训练权重（A103 另有本组 48 万步重训扰动权重），在 CPU 上完成推理接入，可返回可试听音频与检测/指标结果：

- **A045 多路神经音频水印与自适应路由**：在 0.5–20 s 的 WAV 语音上嵌入 AudioSeal（A 路）与 PerTh（P 路）水印，对比单路、并联基线与路由方案，返回水印音频与原始检测分数（不使用阈值）。
- **A095 语音匿名化（Projected CFG）**：基于 Seed-VC V2 与 Projected CFG 的免训练匿名化，对 0.8–5 s 语音默认使用 Smooth-21 投影（可切 Global / Token），返回匿名化音频、CAM++ 说话人相似度与音频统计。
- **A103 AudioShield 语音隐私保护**：在 VITS 潜空间向 1–5 s 短语音加入通用扰动以对抗 ASR，提供官方预训练与 48 万步重训两套权重，返回 16 kHz WAV。

## 2. 论文与代码来源

- **A045**
  - 论文：Yuan, Huang, Sun, Jin, Zhang. *Multiplexing Neural Audio Watermarks with Adaptive Routing*. arXiv:2511.02278 v3（SLT 2026），<https://arxiv.org/abs/2511.02278>。
  - 代码与权重：作者仓库 `eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing`，HEAD `640465b`（<https://github.com/eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing>）；`audio_seal` 与 `masknet_at_p` 使用历史发布 tag `v0.2.0-latent600`（commit `cebe3e6`）的 step-600 适配权重 A_T 与历史 MaskNet 路由权重。单路组件为 AudioSeal（`facebookresearch/audioseal`）与 PerTh（`resemble-perth` 1.0.1）。
  - 本组归档：[algorithms/a045/](algorithms/a045/README.md)；第三方许可：上游仓库 Apache-2.0，AudioSeal / PerTh 按各自许可证使用。
- **A095**
  - 论文：Xiang Shi, Han Zhu, Ming Li, Xiaoxiao Miao. *Voice Anonymization Made Simple: Training-Free Anonymization with Projected Classifier-Free Guidance*. arXiv:2610.08276，2026，<https://arxiv.org/abs/2610.08276>。
  - 代码：官方仓库 `xs125-stack/voice_anon_simple`（<https://github.com/xs125-stack/voice_anon_simple>，GPL-3.0，adapted from Seed-VC）；本地副本位于 [algorithms/a095/voice-anon-simple/](algorithms/a095/voice-anon-simple/NOTICE)。
  - 本组归档：[algorithms/a095/](algorithms/a095/README.md)；仅做 CPU 适配（HuBERT 默认 float32、BigVGAN 增加默认关闭的 `clamp_output` 诊断开关），不改方法定义、不重新训练。
- **A103**
  - 论文：Weifei Jin 等，*Whispering Under the Eaves: Protecting User Privacy Against Commercial and LLM-powered Automatic Speech Recognition Systems*，USENIX Security 2025，<https://www.usenix.org/system/files/usenixsecurity25-jin-weifei.pdf>。
  - 基线：`WeifeiJin/AudioShield` @ `d4df96b`（<https://github.com/WeifeiJin/AudioShield/tree/d4df96bfc2f2a78bb2b8d8e1858b7406cb824e8e>，MIT，文本模块另有许可）；本组推理代码与预训练/重训扰动归档于 [algorithms/audioshield/](algorithms/audioshield/)。
- **平台前端基线**：`lym-lab/algorithm_research_frontend` @ `bc0f399`（<https://github.com/lym-lab/algorithm_research_frontend>）。
- **素材许可**：A045 样例输入为 LibriSpeech dev-clean（OpenSLR SLR12，CC BY 4.0；Panayotov et al., ICASSP 2015）utterance 7850-286674-0003 的 PCM_16 转码副本；A095 样例输入为 LibriSpeech dev-clean utterance 2277-149896-0034 的 PCM_16 转码副本；A103 样例输入为 eSpeak NG 合成短句。来源与 SHA-256 见各 `provenance.json`。
- **权重不随仓库分发**：A045 用 [algorithms/a045/scripts/fetch_weights.py](algorithms/a045/scripts/fetch_weights.py) 下载并校验 7 个文件；A095 用 [algorithms/a095/work/scripts/fetch_weights.py](algorithms/a095/work/scripts/fetch_weights.py) 下载并校验 20 个权重/缓存文件（约 2.43 GiB）；A103 首次启动后端时从同组公开 [Release audioshield-weights-v1](https://github.com/zlflly/algorithm_research_frontend/releases/tag/audioshield-weights-v1)（位于同组赵磊账号的 Fork `zlflly/algorithm_research_frontend`）自动下载并校验三份权重（约 152 MiB）。

## 3. 本组实现内容

在平台基线 `bc0f399` 之上，A045 与 A095 部分未修改 `src/` 源码，仅追加方法配置、样例、脚本与算法归档；`src/` 的改动来自同组 A103 选题（录音、上传与展示适配）。7 个方法均通过平台统一 HTTP 协议接入，`public/methods/index.json` 保留平台基础样例 `image_watermark` / `audio_marker` 并追加 7 个方法。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 7 个方法配置与目录索引 | 已完成 | `public/methods/{audio_seal,perth,parallel_ap,masknet_at_p,patfm,a095_voice_anonymization,audioshield}.json`、`public/methods/index.json`；`npm test` 7/7 |
| A045 五个方法推理服务与样例 | 已完成 | `algorithms/a045/backend/`（`127.0.0.1:8100`）、`public/samples/<method_id>/`、`scripts/create_a045_samples.mjs`、`scripts/verify_closed_loop.mjs`；详见 [docs/a045.md](docs/a045.md) |
| A095 匿名化服务与样例 | 已完成 | `algorithms/a095/platform/service/`（`127.0.0.1:8000`）、`public/samples/a095_voice_anonymization/`；详见 [docs/a095.md](docs/a095.md) |
| A103 AudioShield 服务与样例 | 已完成 | `algorithms/audioshield/`（`127.0.0.1:18793`）、`public/samples/audioshield/`、`src/components/AudioRecorder.jsx` / `Workbench.jsx`、`start.sh`；详见 [docs/a103.md](docs/a103.md) |
| 算法代码与实验证据归档 | 已完成 | `algorithms/a045/`、`algorithms/a095/`、`algorithms/audioshield/`、`docs/audioshield/`、`docs/figures/`、`docs/deployment/` |
| 前端契约测试与构建 | 已完成 | `tests/contract.test.js`（7 项，含 AudioShield 样例一致性）；合并分支 `npm test` 7/7、`npm run build` 通过 |

方法身份口径（详见各详细文档）：`audio_seal` 在网页端加载作者历史 step-600 适配权重 A_T（16 bit payload 已失效，仅作 presence 诊断，非官方基座 A）；`masknet_at_p` 为作者历史发布权重（非论文最终 MaskNet）；`patfm` 为本组按论文 Eq. 4 独立实现（8 项常数自设），论文最终 `MaskNet(A,P)` 权重与 `PA-TFM` 常数作者未发布；A095 的 CAM++ 为客观说话人相似度代理指标；A103 的 VCTK 2,000 条离线评测数字来自队友实验记录。

## 4. 输入、输出与参数

### A045（`audio_seal`、`perth`、`parallel_ap`、`masknet_at_p`、`patfm`）

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，未压缩 WAV（前端 `accept`：`audio/wav`、`audio/x-wav`） | 是 | 单次上传 ≤25 MB；解码后 0.5–20 s、8–48 kHz、1–8 声道，服务端统一降混为 16 kHz 单声道；空文件/非 WAV/越界返回 400；单任务槽位，并发最多等待 10 s 后返回 503 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `message_bits` | 字符串（16 位 0/1） | 默认 `1010000001000101`，必填，最大长度 16 | 16 位水印载荷，同时送入 A、P 两路 |
| `rho`（仅 `patfm`） | 数值 | 默认 0.5，范围 0–1，步长 0.05 | 本项目自设：掩蔽先验容量倾斜 |
| `tonal_offset`（仅 `patfm`） | 数值 | 默认 0.5，范围 0–2，步长 0.1 | 频谱平坦度项偏移，项目自设 |
| `smooth_kernel`（仅 `patfm`） | 整数 | 默认 3，范围 1–9（仅奇数） | 掩码时间轴滑动平均长度 |
| `power_match_to_parallel`（仅 `patfm`） | 布尔 | 默认 `false` | 项目自加控制项：将残差功率缩放到 Parallel A+P 水平 |

输出：水印音频 WAV（16 kHz 单声道 PCM_16，`<method_id>_<task_id 前 8 位>.wav`）与结果报告 JSON（`report_<task_id 前 8 位>.json`，含 `scores.controls` 的 `clean` / `A_only` / `P_only` / `Parallel` 四列与选中列、SNR、残差统计、耗时、内存、权重 SHA-256）。所有分数为原始连续分数，不使用阈值，不输出检出判定或 TPR/FPR。结果由服务端保存在 `outputs/web/<task_id>/`，保留 60 分钟（最多 200 个任务）。

### A095（`a095_voice_anonymization`）

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，WAV / MP3 / FLAC / OGG / M4A（其他类型或视频返回 415） | 是 | 单次上传 ≤10 MB（超出或空文件 413）；ffmpeg 解码为 16 kHz 单声道；解码后输入时长 0.8–5.0 s（越界或解码失败 422）；输出时长上限 60 s；单 worker，1 个运行 + 1 个等待，再多返回 429 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `projection_preset` | 选项 | 默认 `smooth21`；可选 `smooth21`（scale1=1.1 / scale2=2.8）、`smooth`（与 Smooth-21 同预设）、`global`（1.2 / 2.9）、`token`（0.1 / 1.3） | 选择投影方式 |
| `diffusion_steps` | 整数 | 默认 30，范围 10–50 | 扩散步数 |
| `intelligibility_cfg_rate` | 数值（可选） | 留空 = 预设值（Smooth-21 为 1.1），范围 0–5，步长 0.05 | 可懂度 CFG 系数 |
| `similarity_cfg_rate` | 数值（可选） | 留空 = 预设值（Smooth-21 为 2.8），范围 0–5，步长 0.05 | 说话人相似度 CFG 系数 |

输出：`anonymized.wav`（本次实测为 22.05 kHz 单声道，时长可能长于输入）与 `metrics.json`（本次实测 CAM++ 源-输出余弦相似度、音频统计、耗时与任务元信息），通过 `files/<job_id>/<filename>` 下载。结果保存在 `algorithms/a095/platform/data/results/<job_id>/`，保留 24 小时（`A095_RETAIN_HOURS`）后自动清理。

### A103（`audioshield`）

`POST /process` 使用 multipart 表单，三个字段均必填。

| 字段 | 约束 |
| --- | --- |
| `method_id` | 固定为 `audioshield` |
| `input_file` | 1 个 16 位 PCM WAV，1–5 秒，单声道或双声道，最多 2 MiB；支持 8、16、22.05、24、32、44.1、48 kHz |
| `parameters` | JSON 字符串，唯一参数为 `weights`：默认 `{"weights":"official"}`，可选 `{"weights":"retrained"}` |

输出：一个 16 kHz 单声道 16 位 PCM WAV 结果，页面可试听并下载；参数记录由前端另行导出。单进程一次接受一个推理任务，忙时返回 429；服务不归档输入，结果在内存保留最多 10 分钟或最近 64 份，重启即清空。

## 5. 环境与安装

已验证环境：华为云 CPU 实例 `ecs-743c`（Ubuntu 22.04.5 LTS，内核 5.15.0-186-generic，8 vCPU / 15.2 GiB，无 GPU，仅 CPU 推理），Python 3.10.12，Node.js v22.23.0；前端依赖 react 19.2.8、react-dom 19.2.8、lucide-react 0.468.0、vite 6.4.3。

- **A045**：Python 3.10.12；torch 2.10.0+cpu、torchaudio 2.10.0+cpu、soundfile 0.12.1、numpy 1.26.4、scipy 1.15.3、pesq 0.0.4、pystoi 0.4.1、matplotlib 3.10.9、audioseal 0.1.4、resemble-perth 1.0.1、fastapi 0.162.5、uvicorn 0.54.0、python-multipart 0.0.32；常驻内存约 0.8 GB，6.22 s 样例单次推理约 2.4–3.5 s。
- **A095**：Python 3.10.12；torch 2.4.0+cpu、torchaudio 2.4.0+cpu、fastapi 0.115.6、uvicorn 0.34.0、python-multipart 0.0.20、numpy 1.26.4、soundfile 0.12.1、requests 2.34.2；系统需 `ffmpeg`；单 worker、线程数 2，4 s 输入 30 步在当前 8 vCPU 实例约 84–114 s，旧 3.6 GB 实例约 5–6 分钟。
- **A103**：Python 3.10.12；torch 2.2.2+cpu、fastapi 0.115.12、uvicorn 0.33.0、numpy 1.24.4、scipy 1.10.1、python-multipart 0.0.20；建议预留 2 GB 可用内存，约 2.8 s 样例单次推理约 1–2 s。

获取提交分支（已克隆可跳过）：

```bash
git clone -b submission https://github.com/qwq624428/algorithm_research_frontend.git
cd algorithm_research_frontend
```

按顺序执行安装（在仓库根目录开始）：

```bash
# 1) 前端
npm install
npm test
npm run build

# 2) A045 算法服务与 7 个权重文件
cd algorithms/a045
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0+cpu torchaudio==2.10.0+cpu
.venv/bin/pip install \
  soundfile==0.12.1 numpy==1.26.4 scipy==1.15.3 pesq==0.0.4 pystoi==0.4.1 \
  matplotlib==3.10.9 audioseal==0.1.4 resemble-perth==1.0.1 \
  fastapi==0.162.5 uvicorn==0.54.0 python-multipart==0.0.32
.venv/bin/python scripts/fetch_weights.py

# 3) A095 算法服务与 20 个权重/缓存文件（约 2.43 GiB）
cd ../a095
python3.10 -m venv .venv
.venv/bin/pip install torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r "voice-anon-simple/Projected CFG Anonymization/requirements.txt"
.venv/bin/pip install -r experiments/requirements.txt
.venv/bin/pip install -r platform/service/requirements.txt
.venv/bin/python work/scripts/fetch_weights.py

# 4) A103 算法服务（三份权重在首次启动后端时自动下载并校验）
cd ../audioshield
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

权重来源、大小与 SHA-256 见 [A045 归档 README](algorithms/a045/README.md)、[A095 归档 README](algorithms/a095/README.md) §3 与 [A103 本地演示指南](docs/audioshield/demo.md)（离线环境可从同组 Release 手动下载 [AudioShield-demo-weights.zip](https://github.com/zlflly/algorithm_research_frontend/releases/download/audioshield-weights-v1/AudioShield-demo-weights.zip) 并解压到 `algorithms/audioshield/weights/`；Python 和 npm 依赖需在断网前装好）。`.venv/`、权重、`platform/data/`、`outputs/` 等已被 `.gitignore` 忽略，不提交。

## 6. 启动与运行

1. **启动三个算法服务**（各自独立 venv，默认仅监听回环）：

```bash
# 终端 1：A045（127.0.0.1:8100），仓库根目录执行
cd algorithms/a045 && ./.venv/bin/python -m backend --host 127.0.0.1 --port 8100 --log-level warning
curl -s http://127.0.0.1:8100/healthz    # status=ok, pipeline_mode=real, 5 个方法

# 终端 2：A095（127.0.0.1:8000），首次先复制 .env
cd algorithms/a095/platform/service && cp .env.example .env && ./start.sh
curl -s http://127.0.0.1:8000/healthz    # {"ok":true,"problems":[],...}

# 终端 3：A103（127.0.0.1:18793），首次启动自动下载并校验权重
cd algorithms/audioshield && .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 18793
curl -s http://127.0.0.1:18793/health     # {"method_id":"audioshield","weights":["official","retrained"]}
```

接口地址：7 份方法 JSON 的 `adapter.endpoint` 默认分别为 A045 `http://127.0.0.1:8100/process`、A095 `http://127.0.0.1:8000/process`、A103 `http://127.0.0.1:18793/process`。A045 默认 CORS 允许 `http://127.0.0.1:4173` 与 `http://127.0.0.1:5173`，A103 默认允许 `127.0.0.1` / `localhost` 的 4173 与 5173，A095 默认 `A095_CORS_ORIGINS=*`；A045 默认仅允许回环绑定（非回环需显式 `A045_ALLOW_PUBLIC=1`）。仓库根目录的 `./start.sh` 是 **A103/AudioShield 的便捷脚本**（启动 A103 后端 18793 与前端预览 4173，`./start.sh --restart` 重启，`tmux attach -t algorithm-research-frontend` 查看日志）；要一次演示全部 7 个方法，请按上面启动三个后端再启动前端预览。

2. **启动前端并找到本组方法**：

```bash
# 仓库根目录
npm install
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

浏览器打开 `http://127.0.0.1:4173/`，方法集合中包含本组 7 个方法与平台基础样例；也可直接访问：

- A045：`#/methods/audio_seal`、`#/methods/perth`、`#/methods/parallel_ap`、`#/methods/masknet_at_p`、`#/methods/patfm`
- A095：`#/methods/a095_voice_anonymization`
- A103：`#/methods/audioshield`

3. **第一次运行**：
   - A045：打开 `#/methods/audio_seal`，点击“用样例试一试”（自动载入 `samples/audio_seal/input.wav` 与默认 `message_bits=1010000001000101`），点击“开始处理”，约 2.5–3 s 返回水印音频与报告 JSON；其余 4 个方法各有对应样例。
   - A095：打开 `#/methods/a095_voice_anonymization`，点击“用样例试一试”（`projection_preset=smooth21`、`diffusion_steps=30`、两个 CFG 系数留空），点击“开始处理”；CPU 单任务，4 s 输入约 84–114 s，请保持页面打开。
   - A103：打开 `#/methods/audioshield`，在“官方预训练”下点击“用样例试一试”与“开始处理”（约 1–2 s），再切换“本组重训 · 48 万步”重复对比。

4. **结果位置、下载与清理**：
   - A045：`algorithms/a045/outputs/web/<task_id>/`，经 `http://127.0.0.1:8100/files/<task_id>/<file>` 下载，60 分钟后自动清理；页面结果区可试听并“下载结果”“下载参数记录”。手动清理可在停止服务后删除对应任务目录。
   - A095：`algorithms/a095/platform/data/results/<job_id>/`（`anonymized.wav`、`metrics.json`），经 `http://127.0.0.1:8000/files/<job_id>/<filename>` 下载，保留 24 小时后自动清理；页面“清空本页”只清浏览器状态，不删除服务端文件。
   - A103：结果在内存保留最多 10 分钟或最近 64 份，重启即清空；页面可试听并下载音频与参数记录，已下载文件由用户自行清理。

算法配置文件位置：`public/methods/audio_seal.json`、`public/methods/perth.json`、`public/methods/parallel_ap.json`、`public/methods/masknet_at_p.json`、`public/methods/patfm.json`、`public/methods/a095_voice_anonymization.json`、`public/methods/audioshield.json`；目录索引 `public/methods/index.json`。

在线接口示例（仓库根目录执行，A095 约 1–2 分钟、其余约 3 s）：

```bash
curl -s -F audio=@public/samples/audio_seal/input.wav -F method_id=audio_seal \
  -F 'parameters={"message_bits":"1010000001000101"}' \
  http://127.0.0.1:8100/process

curl -s -F audio=@public/samples/a095_voice_anonymization/input.wav \
  -F method_id=a095_voice_anonymization \
  -F 'parameters={"projection_preset":"smooth21","diffusion_steps":30}' \
  http://127.0.0.1:8000/process

curl -s -F method_id=audioshield -F input_file=@public/samples/audioshield/input.wav \
  -F 'parameters={"weights":"official"}' \
  http://127.0.0.1:18793/process
```

离线/自动化入口：`npm run a045:samples`（需 8100，重新生成 5 个 A045 样例与 `provenance.json`）；`node scripts/verify_closed_loop.mjs`（需 4173 预览与 8100，五方法网页闭环验证）；`algorithms/a095/platform/scripts/verify_e2e.py`（A095 端到端验证）；`python3 scripts/make_a103_figure.py`（重新生成 A103 离线评测图）。更多命令见各详细文档 §6。

### 6.1 华为云部署与访问

- **部署位置**：华为云 ECS `ecs-743c`（Ubuntu 22.04.5 LTS，内核 5.15.0-186-generic，8 vCPU / 15.2 GiB，无 GPU，VPC 内网地址 `192.168.0.167`）。
- **运行进程（均仅监听回环）**：A045 算法服务 `127.0.0.1:8100`、A095 算法服务 `127.0.0.1:8000`（`platform/service/start.sh`，`--workers 1`）、A103 算法服务 `127.0.0.1:18793`。共享 ECS 上三个选题的前端预览曾分别使用 4173（A045）、4174（A095）、5173（A103，4173 由 A045 占用），另有个人统一预览 4175 汇总展示 7 个方法。合并后的 `submission` 分支只需一个前端预览（如 `npm run preview -- --host 127.0.0.1 --port 4173 --strictPort`）即可访问全部方法。
- **健康检查**：`curl -s http://127.0.0.1:8100/healthz` 返回 `status=ok`、`pipeline_mode=real` 与 5 个方法；`curl -s http://127.0.0.1:8000/healthz` 返回 `{"ok":true,"problems":[],"queue":{"waiting":0,"running":0,"max_queue":1,"workers":1}}`；`curl -s http://127.0.0.1:18793/health` 返回 `{"method_id":"audioshield","weights":["official","retrained"]}`；`http://127.0.0.1:4173/` 返回页面 200。
- **访问方式**：未开放公网端口、未修改安全组、无 TLS/鉴权，需通过 SSH 隧道访问：`ssh -N -L 4173:127.0.0.1:4173 -L 8100:127.0.0.1:8100 -L 8000:127.0.0.1:8000 -L 18793:127.0.0.1:18793 root@<ECS_IP>`。
- **部署验证记录**（2026-12-22，机器可读记录见 [A045 ECS 验证](docs/deployment/a045_ecs_verification.json)、[A045 闭环验证](docs/deployment/a045_closed_loop.json)、[A095 ECS 验证](docs/deployment/a095_ecs_verification.json)、[A103 ECS 验证](docs/deployment/a103_ecs_verification.json)）：三个后端与预览资源均经真实请求核验，预览返回的样例与 `public/samples/` 对应文件逐字节一致；A045 五方法闭环 0 失败；A095 展示样例真实推理 job `9d02acef0b67`（Smooth-21 / 30 步，CAM++ 0.129394，总耗时 113.41 s）、归档校验 362/362；A103 三份权重 SHA-256 与 `inference.py` 一致，`official` 0.79 s / `retrained` 0.74 s 返回 200 与 90,144 B WAV，重复请求输出一致、与仓库样例最大绝对差 1 LSB，错误路径返回 400/400/422/422/422/413；`npm test` 7/7、`npm run build` 通过。

## 7. 样例与实际结果

三组样例均为真实输入与真实推理输出，文件、参数与追溯信息见各目录 `provenance.json`（A103 见 [docs/deployment/a103_ecs_verification.json](docs/deployment/a103_ecs_verification.json)）。A045 输入为 LibriSpeech dev-clean 真实女声 utterance 7850-286674-0003（6.22 s，16 kHz 单声道，PCM_16 转码副本，5 个方法目录各一份）；A095 输入为 LibriSpeech dev-clean 真实女声 utterance 2277-149896-0034（4.005 s，16 kHz 单声道，PCM_16 转码副本）；A103 输入为 eSpeak NG 合成短句 “A little blue bird is singing by the window.”（约 2.816 s）。

| 选题 | 方法 | 输入 | 输出 | 参数 | 实测结果与观察重点 |
| --- | --- | --- | --- | --- | --- |
| A045 | `audio_seal` | [input.wav](public/samples/audio_seal/input.wav) | [output.wav](public/samples/audio_seal/output.wav) | `message_bits=1010000001000101` | 历史适配权重 A_T：clean A=0.0156 → A=0.9452、P=0.0000，SNR≈31.02 dB；分数用于 presence 诊断（16 bit payload 已失效） |
| A045 | `perth` | [input.wav](public/samples/perth/input.wav) | [output.wav](public/samples/perth/output.wav) | 同上 | P 路单路：clean P=0.0000 → P=1.0000（A=0.0084），SNR≈15.59 dB；可听度代价高于 A 路 |
| A045 | `parallel_ap` | [input.wav](public/samples/parallel_ap/input.wav) | [output.wav](public/samples/parallel_ap/output.wav) | 同上 | Eq. 1 直接叠加：A=0.9473、P=1.0000，SNR≈15.47 dB；额外质量代价主要来自 P 路 |
| A045 | `masknet_at_p` | [input.wav](public/samples/masknet_at_p/input.wav) | [output.wav](public/samples/masknet_at_p/output.wav) | 同上 | 作者历史 MaskNet 权重：A=0.9472、P=1.0000，SNR≈15.47 dB；两通道掩码均值 0.99796 / 0.9999993，与 Parallel 几乎一致 |
| A045 | `patfm` | [input.wav](public/samples/patfm/input.wav) | [output.wav](public/samples/patfm/output.wav) | `message_bits=1010000001000101`、`rho=0.5`、`tonal_offset=0.5`、`smooth_kernel=3`、`power_match_to_parallel=false` | 独立实现 Eq. 4：A=0.1049、P=0.0000，SNR≈35.52 dB；默认常数下掩码过度衰减，检测分数很低 |
| A095 | `a095_voice_anonymization` | [input.wav](public/samples/a095_voice_anonymization/input.wav) | [output.wav](public/samples/a095_voice_anonymization/output.wav) | `projection_preset=smooth21`、`diffusion_steps=30`、CFG 留空（1.1 / 2.8） | 输出 22.05 kHz 7.129 s（输入 4.005 s，时长比 1.78），CAM++ 0.129394（同人自比 1.0），输出 RMS −8.82 dBFS、削波 4.75%，推理 109.9 s / 总耗时 113.41 s；指标见 [metrics_smooth21.json](public/samples/a095_voice_anonymization/metrics_smooth21.json) |
| A103 | `audioshield` | [input.wav](public/samples/audioshield/input.wav) | [official.wav](public/samples/audioshield/official.wav) | `weights=official` | 官方预训练扰动，16 kHz 单声道 WAV（90,144 B）；ECS 实测 0.79–1.03 s |
| A103 | `audioshield` | [input.wav](public/samples/audioshield/input.wav) | [retrained.wav](public/samples/audioshield/retrained.wav) | `weights=retrained` | 本组 48 万步重训扰动，16 kHz 单声道 WAV（90,144 B）；ECS 实测 0.74–0.75 s |

离线实验记录（来自各选题前期/队友实验，合并分支与 2026-12-22 ECS 复核未重跑，完整图表见 [A045 详细说明 §7](docs/a045.md)、[A095 详细说明 §7](docs/a095.md)、[A103 详细说明 §7](docs/a103.md)）：

- **A045 formal30**（30 条 LibriSpeech dev-clean × 8 变体 × 6 条件，CPU）：MP3、OPUS、RS8、LP3400 下 A / P / Parallel 检测分数基本稳定，GN20 是唯一大幅退化条件（A 0.499、P 0.644、Parallel 0.663，全部为原始分数）；clean 质量 A 27.00 dB / P 15.64 dB / Parallel 15.28 dB SNR，PA-TFM 质量最高（34.72 dB）但检测失败（presence 0.016–0.044）；历史 `MaskNet_AT_P` 接近恒等，独立重实现的 11,090 参数 `MaskNet(A,P)` 路由器 Phase 1/1b 无变体通过门槛（负结果，已停止）。
- **A095 formal30**（30 条 LibriSpeech dev-clean，30 步，CPU）：Smooth-21 CAM++ 0.265±0.085 vs Seed-VC Baseline 0.309±0.085，配对 ΔCAM++ −0.044 [−0.069, −0.019]（p=0.001）；但 ECAPA 方向不显著（+0.004 [−0.018, +0.025]）、Δ逐句 WER +0.021 [−0.004, +0.046]、2×2 消融中投影项使 CAM++ 升高（方向与预期相反）；输出 PCM16 削波率 6.19%（Smooth-21）。
- **A103 离线评测**（VCTK 2,000 条，Whisper-large-v3 迁移/NISQA，队友记录）：原音 PSR 0.05% / CER 0.69% / WER 1.95% / NISQA 3.99；官方预训练 PSR 80.47% / CER 70.08% / WER 96.86% / NISQA 2.46（ASR 有效 1,623）；本组重训 PSR 91.33% / CER 91.28% / WER 127.29% / NISQA 2.38（ASR 有效 796）。各组有效样本差异很大，不能仅凭 PSR 排名判断优劣；页面不运行 ASR 或 NISQA。

![A045 formal30 检测分数热图](docs/figures/a045/detection_heatmaps.png)

*图 1：A045 8 变体 × 6 条件的原始检测分数均值热图（来源与 SHA-256 见 [docs/figures/a045/README.md](docs/figures/a045/README.md)）。*

![A095 各方法 CAM++/ECAPA/WER 均值与 95% CI](docs/figures/a095/method_ci.png)

*图 2：A095 9 个方法在 30 条样本上的 CAM++、ECAPA、WER 与削波率（均值与 95% CI；来源见 [docs/figures/a095/README.md](docs/figures/a095/README.md)）。*

![A103 离线 VCTK 2,000 条评测汇总](docs/audioshield/figures/asr_privacy_nisqa.png)

*图 3：A103 离线 VCTK 2,000 条 Whisper-large-v3 / NISQA 评测汇总（数值来自队友离线记录 [result_audit.json](docs/audioshield/result_audit.json)，由 [scripts/make_a103_figure.py](scripts/make_a103_figure.py) 绘制，来源与 SHA-256 见 [docs/audioshield/figures/README.md](docs/audioshield/figures/README.md)）。*

## 8. 验证与已知限制

**实际执行过的测试与验证**：

- 合并分支（`submission`）：`npm test` 7/7 通过（含平台契约、音频标记、外部算法调用与 AudioShield 目录/参数/样例一致性）、`npm run build` 通过；7 份方法 JSON 均通过 `validateManifest`，样例文件与 `index.json` 完整；迁移后的文档相对链接已校验可解析（`algorithms/a045/`、`algorithms/a095/` 归档内保留原样校验清单）。
- A045：归档契约测试 100 项通过、12 项因不分发 `data/bench/` 跳过；各 `evidence/**/checksums.sha256` 全部通过；2026-12-16 五方法自动化闭环 0 失败，2026-12-22 ECS 复核五方法闭环 0 失败、样例与预览逐字节一致、四条失败路径均 400（见 [docs/a045.md §8](docs/a045.md)）。
- A095：归档校验 `ARCHIVE_SHA256SUMS` 362/362 通过；formal30 270/270 成功、20/20 完整性检查 PASS、12/12 基线因果审计通过（封存于 [algorithms/a095/work/evidence/](algorithms/a095/work/evidence/formal30_20261121_cpu/README.md)）；2026-12-16 验收两次真实 CPU 推理与 7 条错误路径；2026-12-22 ECS 健康检查 200、展示样例 job `9d02acef0b67`、预览样例逐字节一致（见 [docs/a095.md §6.1](docs/a095.md)）。
- A103：仓库 `npm test` 7/7、`npm run build` 通过；2026-12-22 ECS 复核三份权重 SHA-256 与 `inference.py` 一致、`official` / `retrained` 真实推理返回 200 与可下载 WAV、重复请求输出一致（与仓库样例差 ≤1 LSB）、未知方法/非 JSON/未知权重/多余参数/非 WAV/超 2 MiB 分别返回 400/400/422/422/422/413 与中文提示；队友在验证环境中用 Chromium 实测覆盖目录进入、刷新、缺失文件提示、两种样例、窄屏独立上传、试听、下载和移除（见 [docs/a103.md §8](docs/a103.md)）。
- **浏览器人工验收边界**：自动化闭环、真实推理与页面资源已验证；A045 / A095 的逐项人工点击与试听清单见 [A045 BROWSER_ACCEPTANCE.md](algorithms/a045/BROWSER_ACCEPTANCE.md) 与 [A095 BROWSER_ACCEPTANCE.md](algorithms/a095/BROWSER_ACCEPTANCE.md)（归档文档中部分人工项仍记为 PENDING）。

**接口可用性与访问条件**：华为云 ECS 回环服务运行期间可用（§6.1）；未开放公网端口、未修改安全组、无 TLS/鉴权，需 SSH 隧道访问。单任务串行服务在忙时按各自规则返回 429 / 503，取消只停止浏览器等待，已开始的计算可能继续。

**已知限制**：

- A045：`audio_seal` 使用历史 step-600 适配权重 A_T（16 bit payload 位窗全对 0/180，仅作 presence 诊断，非官方基座 A）；`masknet_at_p` 为作者历史发布权重，掩码饱和为恒等、输出与 Parallel 几乎不可分；`patfm` 为本组独立实现（8 项常数自设），默认常数下检测失败；独立重实现的 `MaskNet(A,P)` pilot 为负结果；全部分数为原始连续分数，不使用阈值、不报告 TPR/FPR；结果保留 60 分钟（最多 200 任务）。
- A095：CAM++ 为客观说话人相似度代理指标，ECAPA 方向不一致、WER 点估计略差、投影项消融方向与预期相反；输出存在削波（Smooth-21 6.19%）；固定 4 s 女性 AR 参考音频作为 AR context，输出时长可能长于输入；单 worker、1 个等待队列，再多返回 429；4 s 输入约 84–114 s；formal30 离线实验在前期实例完成，未在合并分支重跑。
- A103：固定说话人 ID 0 与随机种子 1234，可能改变音色；1–5 s 英文短语音以外未验证；VCTK 2,000 条离线指标来自队友实验记录（各组 ASR 有效条数 1,999 / 1,623 / 796 不同），本机部署复核未重跑离线评测、未重新训练；结果在内存保留最多 10 分钟或最近 64 份，服务不归档输入。
- 仓库不包含模型权重、训练数据、`.venv` 或服务凭据；权重通过上述脚本或 Release 获取，各归档证据清单按其原有范围校验。

## 9. 附加文档

- 各选题详细说明：[A045 详细说明](docs/a045.md) · [A095 详细说明](docs/a095.md) · [A103 详细说明](docs/a103.md)
- 算法归档与本地演示：[A045 算法归档 README](algorithms/a045/README.md) · [A095 算法归档 README](algorithms/a095/README.md) · [A103 本地演示指南](docs/audioshield/demo.md)
- 图表与评测来源：[A045 图表说明](docs/figures/a045/README.md) · [A095 图表说明](docs/figures/a095/README.md) · [A103 图表说明](docs/audioshield/figures/README.md) · [A103 离线评测明细](docs/audioshield/result_audit.json) · [A103 绘图脚本](scripts/make_a103_figure.py)
- 部署与验收记录：[A045 ECS 验证](docs/deployment/a045_ecs_verification.json) · [A045 闭环验证](docs/deployment/a045_closed_loop.json) · [A095 ECS 验证](docs/deployment/a095_ecs_verification.json) · [A103 ECS 验证](docs/deployment/a103_ecs_verification.json) · [A045 浏览器验收清单](algorithms/a045/BROWSER_ACCEPTANCE.md) · [A045 部署说明](algorithms/a045/DEPLOYMENT.md) · [A095 浏览器验收清单](algorithms/a095/BROWSER_ACCEPTANCE.md) · [A095 方法展示审计](algorithms/a095/METHOD_DISPLAY_AUDIT.md)
- 方法配置与样例：[方法索引](public/methods/index.json) · [audio_seal.json](public/methods/audio_seal.json) · [perth.json](public/methods/perth.json) · [parallel_ap.json](public/methods/parallel_ap.json) · [masknet_at_p.json](public/methods/masknet_at_p.json) · [patfm.json](public/methods/patfm.json) · [a095_voice_anonymization.json](public/methods/a095_voice_anonymization.json) · [audioshield.json](public/methods/audioshield.json) · 样例目录 `public/samples/<method_id>/`
- 脚本与测试：[A045 样例生成器](scripts/create_a045_samples.mjs) · [A045 网页闭环验证](scripts/verify_closed_loop.mjs) · [A095 端到端验证脚本](algorithms/a095/platform/scripts/verify_e2e.py) · [A103 权重自动下载](algorithms/audioshield/demo_weights.py) · [前端契约测试](tests/contract.test.js) · [A103 便捷启动脚本（A103 后端 + 前端预览）](start.sh)
- 平台文档：[平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [接入自查清单](docs/接入自查清单.md) · [贡献指南](CONTRIBUTING.md)
