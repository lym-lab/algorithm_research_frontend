# 第N036组：基于压缩感知的音频半脆弱水印

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 N036 组 |
| 选题名称 | 基于压缩感知的音频半脆弱水印 |
| 成员 | 王俊贤（GitHub：[@wang-jun-xian](https://github.com/wang-jun-xian)）——论文复现、核心算法、上半场汇报；何雨晨（GitHub：[@yuluo-xc](https://github.com/yuluo-xc)）——根因溯源、工程改进、实验与平台适配、下半场汇报 |
| 方法 ID | `group_n036_audio_watermark` |
| 本组仓库与提交分支 | 源码仓库 [yuluo-xc/N036_audio_lab](https://github.com/yuluo-xc/N036_audio_lab)（`main`，提交 [`2f45182`](https://github.com/yuluo-xc/N036_audio_lab/commit/2f45182)）；本 Fork 提交分支 [`group_n036_submission`](https://github.com/yuluo-xc/algorithm_research_frontend/tree/group_n036_submission) |

本组复现论文《A semi fragile watermarking algorithm based on compressed sensing applied for audio tampering detection and recovery》（Hu et al., MTAP 2022）的音频半脆弱水印方法：对语音做帧级（20 ms）内容保护，既能对压缩、重采样等常规处理保持容忍，又能在内容被剪接、替换、置零时**盲检测**并定位到被篡改的帧，再尝试**恢复**被改内容。适用素材为短语音/音频（WAV、FLAC、MP3 等，≤30 秒）；目标效果是“改没改、改在哪”可靠回答，而“改前是什么”如实报告为“填过但未还原”（见第 8 节限制）。

## 2. 论文与代码来源

- 论文：Hu, Y. et al., *A semi fragile watermarking algorithm based on compressed sensing applied for audio tampering detection and recovery*, Multimedia Tools and Applications (2022)，DOI [10.1007/s11042-022-12719-0](https://doi.org/10.1007/s11042-022-12719-0)。精读笔记与公式对照见 [N036 报告第 2 章](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/PROJECT_REPORT.md)；论文 PDF 因版权不随仓库分发。
- 使用的 baseline / 开源项目：**作者未公开实现**，本组从论文公式与结果表独立复现；实验语料用公开数据 —— LibriSpeech 测试集片段（CC BY 4.0）与公开 CET4 听力材料，预处理规范见 [docs/EXPERIMENTS.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/EXPERIMENTS.md)。
- 本组算法代码位置：[audio_watermark/](https://github.com/yuluo-xc/N036_audio_lab/tree/main/audio_watermark)（21 个 Python 模块，约 2,945 行）；平台适配层：[`platform_adapter.py`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/audio_watermark/platform_adapter.py) + [`web.py`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/audio_watermark/web.py) 的 `/platform/*` 路由。
- 第三方依赖与许可：numpy（BSD-3）、scipy（BSD-3）、PyWavelets（MIT）、soundfile（BSD-3）、matplotlib（PSF/BSD）、fastapi/uvicorn（MIT）、python-multipart（Apache-2.0）；LibriSpeech（CC BY 4.0，引用见 N036 报告“数据与引用”）。无模型权重、无训练。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 论文核心算法：分帧/分组 → DCT 低中频系数 → 共享随机测量矩阵压缩出 k 个参考值 → 量化 + 比特串 → DWT/QIM 嵌入 → 盲检测定位 → 组级恢复 | 已完成 | [audio_watermark/](https://github.com/yuluo-xc/N036_audio_lab/tree/main/audio_watermark)（`framing`/`transform`/`cs`/`quantize`/`embed`/`detect`/`recover`/`pipeline`）；`pytest` 44 项通过 |
| 论文表 2/3/4 复现与偏差归因（检测 1.000 / 干净误报 0；恢复 20% 仅 7.25 dB vs 论文 40.45 dB；查到 8 bit 量化误差被病态子矩阵放大约 200 倍的根因） | 已完成 | 190 例正式套件 + 777 例三预设全量；[报告 §3.4–§4.2](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/PROJECT_REPORT.md) |
| 三套预设的工程改进：3 级 DWT + 24 bit 动态检测码、大 M/k、测量矩阵 QR 行正交化、盲编码增益补偿、AAC ≤2048 尾裁剪 | 已完成 | `configs/`（11 套实验配置）、`audio_watermark/presets/`；777 例验证与失败探索记录见 [报告 §4.4–§4.5](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/PROJECT_REPORT.md) |
| 网页演示（准备音频 → 模拟篡改 → 检测与恢复、四联图、音频回放下载） | 已完成 | `audio_watermark/static/`；本地 `03_web.cmd`；线上 <http://124.70.92.208:8000> |
| 平台适配层：`POST /platform/process`（免 Basic 认证、开放 CORS、结果文件白名单、参数显式校验）+ `GET /platform/files/{token}/{file}` | 已完成 | [`platform_adapter.py`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/audio_watermark/platform_adapter.py)、`web.py`；契约测试 [`tests/test_platform.py`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/tests/test_platform.py)（3 项）；样例经真实 HTTP 契约生成（`scripts/make_platform_samples.py`） |
| 云端部署（华为云 ECS Ubuntu 24.04，1 vCPU / 2 GiB，systemd 托管） | 已完成 | `deploy/install.sh`；[docs/DEPLOY.md §5](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/DEPLOY.md) |

与论文的偏差都在 N036 报告的 [§2.6 假设表](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/PROJECT_REPORT.md)（A-01～A-10，如帧长 884/880 点、索引键控选位、LASSO 求解等）逐条声明。

## 4. 输入、输出与参数

输入字段：

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频（**WAV / FLAC / MP3 / OGG / AIFF** 等 libsndfile 可读格式；**不支持 M4A / AAC / AMR / WMA** 等需 ffmpeg 解码的容器；服务端重采样到 44.1 kHz 单声道） | 是 | ≤10 MB，时长 ≤30 秒（建议 5 秒左右短语音）；超长 / 空音频 / 不支持的格式返回 400 与中文错误说明 |

参数字段：

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `preset` | 下拉 | 默认 `best_recovery`；可选 `paper_faithful` / `best_balanced` / `best_recovery` | 三套预设：`paper_faithful` 贴近论文（保真最高，嵌入 SNR 28.29/32.36 dB）；`best_balanced` 恢复增强（保 SNR，10 bit 参考值，0–1.07 kHz）；`best_recovery` 恢复最佳（放宽 SNR 至 22.33/26.40 dB，大 M、24 bit 动态检测码、QR，综合推荐） |
| `tamper_type` | 下拉 | 默认 `zero_range`；可选 `zero_range` / `random_frames` / `replace` / `none` | 演示用受控篡改：区间置零 / 随机帧破坏 / 区间替换 / 不改动 |
| `tamper_start` | 数字（秒） | 0–30（步长 0.1），默认 0.3 | `zero_range`、`replace` 的区间起点 |
| `tamper_end` | 数字（秒） | 0–30（步长 0.1），默认 0.6 | 区间终点，需大于起点（`tamper_start`） |
| `tamper_ratio` | 数字 | 0.05–0.6（步长 0.05），默认 0.2 | `random_frames`、`replace` 的破坏比例 |

未列出的参数会被服务端显式拒绝（400）。

输出（接口返回 5 个结果文件，页面均可预览/下载）：

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `detection_recovery.png` | PNG | 四联图：原图（预处理后）/ 水印后 / 被篡改（红色高亮被判定的帧）/ 恢复估计 |
| `recovered.wav` | WAV（float32 44.1 kHz 单声道） | 组级恢复后的音频；恢复段是“填过”的带噪估计，不保证还原原内容 |
| `report.json` | JSON | 完整审计：配置/预设、篡改真值、嵌入 SNR、逐帧检测、被标记区间、恢复组与指标（recall、FPR、损坏区局部增益、恢复 SNR、LSD） |
| `watermarked.wav` | WAV | 嵌入水印后的音频（发送端中间产物，便于对照） |
| `attacked.wav` | WAV | 模拟篡改后的音频（检测与恢复的输入） |

`report.json` 中的 `flagged_intervals_seconds` 给出被判定篡改的连续时间区间，`metrics.recall / fpr / region_gain_db / recovered_snr_db` 为本次运行的自评指标（有真值时可算）。

## 5. 环境与安装

- 已验证环境：**Ubuntu 24.04**（华为云 ECS，1 vCPU / 2 GiB，无 GPU，Blas 单线程）与 **Windows 11**（本地开发/测试），Python 3.12.7（基准 `requirements.txt`：numpy 1.26.4、scipy 1.13.1、PyWavelets 1.7.0、soundfile 0.13.1、matplotlib 3.9.2、fastapi 0.162.7、uvicorn 0.54.0、python-multipart）。
- CPU/GPU：纯 CPU；单次 5 秒音频在 1 vCPU 上约 15–40 秒（本机 8 核单线程实测约 13 秒）；内存峰值 < 200 MB；无需 CUDA。
- 依赖文件：[`requirements.txt`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/requirements.txt) 与固定版本 [`constraints-tested.txt`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/constraints-tested.txt)（另有 `pyproject.toml`）。
- 权重：**无模型权重**（纯信号处理算法）；语料与实验产物不随仓库分发，可按 [docs/EXPERIMENTS.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/EXPERIMENTS.md) 用公开数据集重建。
- 安装命令（服务端/本机）：

```bash
git clone https://github.com/yuluo-xc/N036_audio_lab.git
cd N036_audio_lab
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt
```

（云端一键部署：`sudo bash deploy/install.sh`，自动建 venv、装依赖、写 systemd 服务与 Basic 口令，见 [docs/DEPLOY.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/DEPLOY.md)。）

## 6. 启动与运行

1. **启动算法服务 / 接口地址**：本组已把服务部署在华为云 ECS，接口为 `http://124.70.92.208:8000/platform/process`（已写入 `public/methods/group_n036_audio_watermark.json` 的 `adapter.endpoint`，前端无需额外配置）。本地复现：`python -m audio_watermark serve --host 127.0.0.1 --port 8000`（或根目录 `03_web.cmd`）。
2. **启动前端**：克隆本 Fork、切到提交分支后：
   ```bash
   git clone https://github.com/yuluo-xc/algorithm_research_frontend.git
   cd algorithm_research_frontend
   git switch group_n036_submission
   npm install
   npm run dev
   ```
   打开 <http://127.0.0.1:5173>，在方法列表中找到「第N036组 · 基于压缩感知的音频半脆弱水印」，进入详情页。
3. **第一次运行**：素材选 `public/samples/group_n036_audio_watermark/input.wav`（或上传任意 ≤30 秒的 WAV/FLAC），参数保持默认（`preset=best_recovery`、`tamper_type=zero_range`、`tamper_start=0.3`、`tamper_end=0.6`、`tamper_ratio=0.2`），点击运行；云端首次约需 20–40 秒。
4. **结果与清理**：结果在页面“结果”区预览/下载（四联图 + 3 个 WAV + `report.json`）。服务端把每次运行结果写入 `--workdir`（默认 `outputs/web/`）下的随机 `<token>/` 目录，**不会自动清理**（约 2–4 MB/次）；清理方式为删除该 `<token>/` 目录（运维/本机手工即可），不会影响其他运行。取消（离开）页面不会中断已在云端开始的计算，结果目录仍会留下；同一时刻只处理一个任务，忙时返回 `429 {"error":"算法服务正忙，请稍后重试"}`。

算法配置文件：[`public/methods/group_n036_audio_watermark.json`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/methods/group_n036_audio_watermark.json)。

离线/本地入口（不依赖云）：N036 仓库的 CLI（`python -m audio_watermark demo`）与本地网页 `03_web.cmd`（Basic 口令默认 `n036demo2026`，云上口令与部署者约定，不写入仓库）；实验复现见 `04_experiments.cmd` 与 docs/EXPERIMENTS.md。

## 7. 样例与实际结果

样例共 4 组、7 个文件（3 个输入音频 + 2 张结果图 + 2 段恢复音频，约 3.6 MB）。输入为公开语料片段：3 组用 LibriSpeech 测试集语音（CC BY 4.0，speaker 6930，5.0 s，44.1 kHz 单声道），1 组用公开 CET4 听力片段（5.0 s，电平约为 test 片段的 2.6 倍）；第 4 组的输入是把 test 片段整体放大 1.9×（峰值 0.96，不削波）。输出均由本组本地/线上同一接口真实运行得到（`scripts/make_platform_samples.py` 经 HTTP 契约生成）：

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 区间置零 0.3–0.6 s → 四联图 | [`input.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/input.wav)（5.0 s） | [`detected_recovered_zero_range.png`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/detected_recovered_zero_range.png) | `best_recovery`，`zero_range`，0.3/0.6 s，ratio 0.2 | 第三联“被篡改”波形里红色高亮帧应落在 0.30–0.60 s；第四联为恢复估计。自测：帧级召回 0.94、干净误报 0、损坏区局部增益 +1.89 dB、被标记 15/260 帧、12 个组触发恢复 |
| 20% 随机帧破坏 → 恢复音频 | [`input.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/input.wav)（5.0 s） | [`recovered_random20_best_recovery.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/recovered_random20_best_recovery.wav)（5.19 s） | `best_recovery`，`random_frames`，ratio 0.2 | 试听恢复结果：恢复段可听出“被填过”的噪声，但远非原声还原。自测：召回 0.98、误报 0、损坏区增益 +1.20 dB、恢复 SNR 7.87 dB、被标记 49/260 帧。输出 5.19 s 是内部按 20 ms 帧 / 10 帧组对齐后的长度 |
| CET4 听力片段（约 2.6× 电平）→ 恢复音频 | [`input_cet4.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/input_cet4.wav)（5.0 s） | [`recovered_cet4_zero_range.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/recovered_cet4_zero_range.wav)（5.19 s） | `best_recovery`，`zero_range`，0.3/0.6 s，ratio 0.2 | 与第 1 行同参数，只换更响的宿主片段：**嵌入 SNR 31.94 dB**（第 1 行 23.85）、**损坏区局部增益 +21.27 dB**（第 1 行 +1.89）、恢复后区域 SNR 26.50 dB；召回 0.94、误报 0、被标记 15/260 帧、12 组触发。试听恢复段明显更接近原声 |
| 同一 test 片段放大 1.9× → 四联图 | [`input_amplified_1p9x.wav`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/input_amplified_1p9x.wav)（5.0 s） | [`detected_recovered_amplified_zero_range.png`](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/samples/group_n036_audio_watermark/detected_recovered_amplified_zero_range.png) | `best_recovery`，`zero_range`，0.3/0.6 s，ratio 0.2 | **嵌入 SNR 23.85 → 29.07 dB（+5.2 dB）**，但损坏区局部增益几乎不变（+1.89 → +1.95 dB）——SNR 主要由宿主电平决定，恢复增益由“量化误差 × 条件数”决定，二者不是一回事；四联图可与第 1 行直接对比 |

**电平效应的读法（对照样例的目的）**：CET4 片段电平约为 test 的 2.6 倍，同一预设下嵌入 SNR 高约 8 dB、恢复增益高一个数量级；而把同一段 test 语音放大 1.9× 只把 SNR 抬了 5.2 dB，恢复增益基本不动。这说明“嵌入 SNR 高”不等于“恢复好”，也解释了论文 45.55 dB 的高 SNR 主要来自更响的宿主电平（QIM 步长 α=0.01 是绝对量），详见 N036 报告 §4.5。放大样例只作受控对照；实际录音不应靠放大到削波来“换分数”。

更全的量级参考（N036 报告 777 例三预设全量）：`best_recovery` 20% 破坏损坏区增益 test **+1.94 dB** / CET4 **+10.21 dB**；8 kHz 重采样误报 27.4% / 10.0%，16 kHz 0% / 3.3%，MP3 128k 11.4% / 17.5%（基线均 ≥49%–100%）；MP3 64k 仍 72.2% / 70.4%（未解决）。

## 8. 验证与已知限制

**已执行的测试与结果**

- N036 仓库 `pytest`：**44 passed**，覆盖算法原语、流水线盲检测、断点续跑、`dev`/`test` 隔离守卫、Web API 与 Basic 认证、平台契约 3 项（[`tests/test_platform.py`](https://github.com/yuluo-xc/N036_audio_lab/blob/main/tests/test_platform.py)：正常链路、错误封装与 400/413/422、CORS 预检、鉴权边界、结果文件白名单）。
- 真实 HTTP 样例生成：`scripts/make_platform_samples.py` 以 `TestClient` 走与平台完全相同的 multipart 契约（`audio` + `method_id` + `parameters`），产物即本节样例。
- 前端：本 Fork `npm test` 与 `npm run build` 通过；方法 JSON 经 `validateManifest`/`validateParameters` 校验（含默认参数与样例路径）。
- 接口状态：**在线**（华为云 ECS `124.70.92.208:8000`；**计划运行至 2027-03-31**，云主机到期后端点不可用，届时按 N036 README 用 `03_web.cmd` 或 `deploy/install.sh` 自建）；自检命令：
  ```bash
  curl -i -X OPTIONS http://124.70.92.208:8000/platform/process   # 期望 204 + Access-Control-Allow-Origin: *
  curl -s -F "audio=@public/samples/group_n036_audio_watermark/input.wav" \
       -F "method_id=group_n036_audio_watermark" \
       -F 'parameters={"preset":"best_recovery","tamper_type":"zero_range"}' \
       http://124.70.92.208:8000/platform/process                    # 期望 JSON：message + artifacts×5
  ```
  若云主机维护或重启，接口可能短暂不可用；`/api/*` 仍保留 Basic 认证（本地页面用），`/platform/*` 免鉴权、仅暴露白名单结果文件。

**已知限制（如实声明）**

- **恢复 ≠ 还原**：20% 破坏下全局恢复 SNR 约 7–10 dB（论文 40.45 dB）。根因已定量定位：8 bit 量化误差（约 2.7×10⁻²）被 κ=134 的病态子矩阵放大约 200 倍；16 bit 时解误差降到 2%（报告 §4.2）。因此恢复音频只是“填过”，听感不还原原内容。
- **半脆弱性未完全达成**：MP3 64k 误报仍 72.2% / 70.4%，AAC 低码率 45%–86%；8 kHz 重采样在 `best_balanced` 仍 27.4% / 10.0%。论文用 BER 报鲁棒性掩盖了这一点（报告 §4.3）。
- **只做 20 ms 帧级定位与 10 帧组级恢复**：真实删除/插入导致帧网格错位时，系统返回 `unsupported_alignment` 明确拒绝恢复（不做伪造恢复）；≤2048 采样点的尾部填充（AAC 常见）自动裁剪后继续。
- **输入与时长**：单文件 ≤10 MB、≤30 秒；格式限 WAV / FLAC / MP3 / OGG / AIFF 等 libsndfile 可读格式（M4A / AAC / AMR / WMA 不支持，会返回 400 中文提示）；内部按 20 ms 帧对齐，输出恢复/水印音频可能略长于输入（如 5.0 s → 5.19 s）；内部重采样到 44.1 kHz 单声道，立体声/多声道会先混为单声道。
- **性能与并发**：单任务锁（同刻只跑一个请求，忙时 429）；1 vCPU 云主机单次约 15–40 秒；本地 8 核单线程约 13 秒；纯 CPU，无 GPU 加速。
- **结果文件不自动清理**：按 token 存于服务端 `outputs/web/<token>/`，需人工/运维清理；取消请求不会回滚已写入文件。
- **无鉴权/无 HTTPS**：`/platform/*` 为公开只读接口（结果 token 随机、不可枚举）；公网为 HTTP，演示用途，不建议处理敏感音频。
- 未实现：盲重同步（删除/插入后的内容级对齐）、BCH/LDPC 纠错、PESQ/MOS 主观听测、GPU 加速（详见 N036 报告 §5）。

## 9. 附加文档与代码入口

- 本组主仓库（源码、文档、测试、实验配置）：<https://github.com/yuluo-xc/N036_audio_lab>（`main` @ [`2f45182`](https://github.com/yuluo-xc/N036_audio_lab/commit/2f45182)）
- 完整技术报告（方法、实验、根因分析、局限）：[docs/PROJECT_REPORT.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/PROJECT_REPORT.md)（对应课程提交的 Word/PDF 版由同一内容导出）
- 实验复现与数据说明：[docs/EXPERIMENTS.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/EXPERIMENTS.md)
- 部署与平台端点（`/platform/*` 契约、云端同步命令）：[docs/DEPLOY.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/DEPLOY.md) 第 3、5 节
- 论文偏离假设表（A-01～A-10）：[docs/ASSUMPTIONS.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/docs/ASSUMPTIONS.md)
- 仓库总览与一键命令：[README.md](https://github.com/yuluo-xc/N036_audio_lab/blob/main/README.md)
- 平台适配源码：[platform_adapter.py](https://github.com/yuluo-xc/N036_audio_lab/blob/main/audio_watermark/platform_adapter.py)、[web.py](https://github.com/yuluo-xc/N036_audio_lab/blob/main/audio_watermark/web.py)、[tests/test_platform.py](https://github.com/yuluo-xc/N036_audio_lab/blob/main/tests/test_platform.py)、[scripts/make_platform_samples.py](https://github.com/yuluo-xc/N036_audio_lab/blob/main/scripts/make_platform_samples.py)
- 本 Fork 方法配置与样例：[public/methods/group_n036_audio_watermark.json](https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/public/methods/group_n036_audio_watermark.json)、[public/samples/group_n036_audio_watermark/](https://github.com/yuluo-xc/algorithm_research_frontend/tree/group_n036_submission/public/samples/group_n036_audio_watermark)
- 论文原文：Hu et al., MTAP 2022，DOI [10.1007/s11042-022-12719-0](https://doi.org/10.1007/s11042-022-12719-0)（PDF 因版权不随仓库分发）

本 Fork 根 README 的完整链接：<https://github.com/yuluo-xc/algorithm_research_frontend/blob/group_n036_submission/README.md>



