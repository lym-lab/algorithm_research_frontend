# A045 算法代码归档：多路神经音频水印与自适应路由

本目录是第 A045 组的算法、实验代码与封存证据归档，随课程前端 fork 一并提交。网页接入（5 个方法配置、样例音频、闭环脚本）与本目录的对应关系见[仓库根 README](../../README.md)。

- 论文：Yuan, Huang, Sun, Jin, Zhang. *Multiplexing Neural Audio Watermarks with Adaptive Routing*. arXiv:2511.02278 v3（SLT 2026），<https://arxiv.org/abs/2511.02278>。
- 作者仓库：`eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing`，HEAD `640465b`；权重与历史路由代码来自历史 tag `v0.2.0-latent600`（commit `cebe3e6`）。
- 归档范围：官方 AudioSeal / PerTh 推理、论文并联基线 `Parallel_A_P`、历史 `MaskNet_AT_P` 与历史 step-600 适配权重 `A_T` 的身份核验、按论文 Eq. 4 独立实现的 `PA-TFM`、`MaskNet(A,P)` 11,090 参数路由器的 Phase 0/1/1b 负结果 pilot，以及 30 条 LibriSpeech dev-clean 正式实验与削波/阈值迁移补充实验。**不包含作者未发布的论文最终 `MaskNet(A,P)` 权重，也未重新训练作者模型。**

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `backend/` | FastAPI 推理服务：`POST /process`、`GET /healthz`、`GET /files/<task_id>/<file>`；WAV 校验、单任务槽位、结果 60 分钟清理 |
| `history-cebe3e6/` | 作者历史发布 `v0.2.0-latent600` 的源码副本（`src/audioseal_st/`、配置、`weights.json`、许可证与第三方声明），被 `backend` 以同目录 `history-cebe3e6/src` 引用 |
| `masknet_ap/` | 本项目独立实现的 `MaskNet(A,P)` 路由器、损失与 Phase 1/1b 训练模块及配置 |
| `scripts/` | 官方基座权重转换（`convert_base_checkpoints.py`）、权重一键获取与校验（`fetch_weights.py`）、PA-TFM 参考实现（`patfm.py`）、单条推理与 web 验收脚本；`scripts/bench/` 为 formal30、阈值迁移、GN20 确认、MaskNet 训练/分析、诊断脚本 |
| `tests/` | 无需权重的契约测试（含 `test_patfm.py`、`test_dual_watermark_contract.py`、`test_masknet_ap_contract.py`）与真实模型测试（`test_web_service.py`、`test_web_service_real.py`） |
| `docs/` | 接口契约、方法身份/展示审计、个人模块报告、交付清单、创新证据与 `docs/bench/` 实验报告（formal30、GN20、MaskNet Phase 0/1/1b、AT payload、PA-TFM 诊断等） |
| `evidence/` | 封存的原始与汇总证据（见下节）；各子目录 `checksums.sha256` 在本归档内全部通过 |
| `constraints-cpu.txt` | 锁定 CPU 版 torch/torchaudio 的约束文件 |
| `DEPLOYMENT.md`、`BROWSER_ACCEPTANCE.md` | 原算法仓库的回环部署与浏览器人工验收记录（归档副本） |

> `docs/`、`DEPLOYMENT.md`、`BROWSER_ACCEPTANCE.md` 为原 ECS 工作区文档的归档副本，命令中的绝对路径已改写为仓库内相对路径；`evidence/` 下的 JSON 运行记录保留原始主机路径作为历史事实，未改写其内容或哈希。

## 环境、安装与权重

已在华为云 CPU 实例（Ubuntu 22.04.5 LTS，8 vCPU / 15.2 GiB，无 GPU）验证，Python 3.10.12。依赖安装只在独立 venv 内执行：

```bash
# 在仓库根目录执行
cd algorithms/a045
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0+cpu torchaudio==2.10.0+cpu
.venv/bin/pip install \
  soundfile==0.12.1 numpy==1.26.4 scipy==1.15.3 pesq==0.0.4 pystoi==0.4.1 \
  matplotlib==3.10.9 audioseal==0.1.4 resemble-perth==1.0.1 \
  fastapi==0.162.5 uvicorn==0.54.0 python-multipart==0.0.32
.venv/bin/python -c "import torch, torchaudio, soundfile, pesq, pystoi; print(torch.__version__)"
```

权重不随仓库分发（根 `.gitignore` 排除 `weights/`、`*.pt`、`*.pth`），按下列来源放置到 `algorithms/a045/weights/`。全部文件的字节数与 SHA-256 同时记录在 `evidence/bench/method_identity.json` 与 `history-cebe3e6/weights.json`。

装好上面的依赖后，在 `algorithms/a045` 运行一条命令即可下载、转换并校验全部 7 个文件（默认 `hf-mirror.com`，失败回退 `huggingface.co`；支持断点续传，已校验通过的文件会跳过）：

```bash
cd algorithms/a045
.venv/bin/python scripts/fetch_weights.py
```

| 目标文件 | 字节数 | SHA-256 | 来源 |
| --- | ---: | --- | --- |
| `weights/generator.pt` | 58,770,103 | `5c23ee044b2c8c87896ab06c7d2d350375463679e999bddbc62283e91fd58933` | 作者 release `v0.2.0-latent600` 的 step-600 适配生成器（A_T） |
| `weights/detector.pt` | 34,623,725 | `b7b3df1beb4e4c10fae2bd77fb78c9fba2ef814db57067ee04f9af728e7d96c9` | 同上，适配检测器（A_T） |
| `weights/masknet.pt` | 70,749 | `58e35d1840029f306b6534134d75352f6c06b4765a3c167a2b4db72bc7867991` | 同上，历史 MaskNet 路由权重（非论文最终 MaskNet） |
| `weights/hf_facebook_audioseal/generator_base.pth` | 58,805,980 | `7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748` | 官方 AudioSeal 基座生成器（`facebook/audioseal`，HF） |
| `weights/hf_facebook_audioseal/detector_base.pth` | 34,667,641 | `8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9` | 官方 AudioSeal 基座检测器（同上） |
| `weights/converted/generator_base.restricted.pt` | 58,751,848 | `ad3ffcd495855b3f204b9aca17e4547c83ee85e6d591a0a70979492997aede66` | 由上一行经 `scripts/convert_base_checkpoints.py` 转换 |
| `weights/converted/detector_base.restricted.pt` | 34,614,683 | `448045ea6024a1835998edba6065b0977b63cef15e8b23244410a5d44866d3de` | 同上 |

也可以手动下载（与作者 release 的 `weights.json` 一致，下载后按上表校验 SHA-256）：

```bash
cd algorithms/a045
# 1) 作者 release v0.2.0-latent600 的 generator.pt / detector.pt / masknet.pt
PYTHONPATH=history-cebe3e6/src .venv/bin/python -m audioseal_st.download --output weights --masknet

# 2) 官方 AudioSeal 基座权重（Meta 官方文件，按脚本中的 SHA-256 校验）
mkdir -p weights/hf_facebook_audioseal
curl -L -o weights/hf_facebook_audioseal/generator_base.pth \
  https://hf-mirror.com/facebook/audioseal/resolve/main/generator_base.pth
curl -L -o weights/hf_facebook_audioseal/detector_base.pth \
  https://hf-mirror.com/facebook/audioseal/resolve/main/detector_base.pth
.venv/bin/python scripts/convert_base_checkpoints.py \
  --source weights/hf_facebook_audioseal --output weights/converted
```

PerTh 权重由 `perth.PerthImplicitWatermarker` 首次运行时从 `resemble-perth` 包内自带缓存机制加载；`audioseal` 官方包同样来自 pip 包。`backend/settings.py` 默认从 `algorithms/a045/history-cebe3e6` 读取上游源码与 `configs/masknet.json`、从 `algorithms/a045/weights/` 读取上表权重。

## 启动服务与调用

首次启动前需已运行上节的 `scripts/fetch_weights.py` 准备 `weights/`。

```bash
cd algorithms/a045
./.venv/bin/python -m backend --host 127.0.0.1 --port 8100 --log-level warning
curl -s http://127.0.0.1:8100/healthz
```

服务默认只监听回环；非回环绑定需显式 `A045_ALLOW_PUBLIC=1`（无鉴权，默认拒绝）。默认 CORS 允许 `http://127.0.0.1:4173` 与 `http://127.0.0.1:5173`。在线调用示例（在仓库根目录执行）：

```bash
curl -s -F audio=@public/samples/audio_seal/input.wav -F method_id=audio_seal \
  -F 'parameters={"message_bits":"1010000001000101"}' \
  http://127.0.0.1:8100/process
```

`method_id` 取 `audio_seal`、`perth`、`parallel_ap`、`masknet_at_p`、`patfm`；`patfm` 额外接受 `rho`、`tonal_offset`、`smooth_kernel`、`power_match_to_parallel`。输入限制：未压缩 WAV、0.5–20 s、8–48 kHz、≤25 MB；输出为 16 kHz 单声道 PCM_16 WAV 与结果 JSON，均通过 `/files/<task_id>/<file>` 下载，结果保留 60 分钟。

## 测试与证据

```bash
cd algorithms/a045
# 无权重契约测试（需 numpy + soundfile；未分发 data/bench/ 时 SplitContract 自动跳过）
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
# 真实模型测试（需要上表权重）
A045_RUN_REAL_TESTS=1 ./.venv/bin/python -m unittest tests.test_web_service_real

# 各证据目录的 SHA-256 清单（本归档内全部通过）
for f in $(find evidence -name checksums.sha256 | sort); do (cd "$(dirname "$f")" && sha256sum -c checksums.sha256); done
```

归档证据索引：

| 路径 | 内容 |
| --- | --- |
| `evidence/bench/formal30/config.json`、`run.json` | 30 条 × 8 变体 × 6 条件正式实验的配置与运行摘要（1,440 条记录；大音频未随仓库分发） |
| `evidence/bench/formal30_analysis/` | 正式实验汇总表、图与自校验清单（19/19 通过） |
| `evidence/bench/gn20_confirmation/` | GN20 阈值迁移确认实验完整证据（520 条记录、图、案例；35/35 通过） |
| `evidence/bench/calibration_pilot/`、`calibration_pilot_analysis/` | 阈值迁移预注册 pilot |
| `evidence/bench/masknet_phase01/`、`masknet_phase1b/` | `MaskNet(A,P)` 独立重实现 Phase 0/1/1b 负结果证据（26/26、91/91 通过） |
| `evidence/bench/diagnostics/` | A_T payload 诊断与 PA-TFM 诊断 |
| `evidence/bench/method_identity.json` | 方法身份、权重字节数与 SHA-256 核验 |
| `evidence/acceptance_20261216/` | 五方法服务闭环与只读预检原始 JSON |

核心数字与结论以仓库根 README §7.2 和 [docs/bench/FORMAL30_REPORT.md](docs/bench/FORMAL30_REPORT.md) 为准：clean 条件下 A 的 SNR 27.00 dB / PESQ 4.458，P 为 15.64 dB / 4.395，Parallel 为 15.28 dB / 4.312；GN20 是唯一造成大幅检测退化的条件；A_T 的 16 bit payload 位窗全对 0/180；PA-TFM 默认常数与独立 MaskNet(A,P) pilot 均为负结果。完整表格、配对区间与报告见 [docs/bench/](docs/bench/)。

## 许可与署名

- 上游多路水印仓库为 Apache-2.0；历史源码副本 `history-cebe3e6/` 保留原仓库 `README.md`、`THIRD_PARTY_NOTICES.md` 与 `licenses/AudioSeal-MIT.txt`，其 README 声明对原仓库原创代码与产物不额外授予许可。
- AudioSeal 及官方预训练权重为 MIT 许可；PerTh 遵循 `resemble-perth` 包及其权重条款；本项目不重新分发上述权重文件。
- 实验语料为 LibriSpeech dev-clean（OpenSLR SLR12，CC BY 4.0；Panayotov et al., ICASSP 2015），仓库只随前端样例分发其中 1 条 utterance（`public/samples/<method_id>/input.wav`），不再分发其他音频。
- 本项目独立实现部分（`backend/`、`masknet_ap/`、`scripts/`、前端接入与文档）与上游/第三方组件的边界见 [docs/DELIVERY.md](docs/DELIVERY.md)、[docs/METHOD_DISPLAY_AUDIT.md](docs/METHOD_DISPLAY_AUDIT.md)。
