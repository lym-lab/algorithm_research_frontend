# A023 组：ORPHEUS 歌声克隆防护（抗源分离与抗转码主动防御）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A023（单人组） |
| 选题名称 | A023 ORPHEUS：抗源分离的歌声转换主动防御（闭源单篇复现与改进） |
| 成员 | 刘翰霖（学号 `1120240872`，人工智能 2401 班，GitHub：`huangdou101`）——单人独立完成论文复现、方法改进、全链路实验、前后端接入、华为云部署与文档撰写 |
| 方法 ID | `bit_1120240872_orpheus_protection` |
| 本组仓库与提交分支 | [huangdou101/algorithm_research_frontend](https://github.com/huangdou101/algorithm_research_frontend) · 分支 `a023_orpheus_submission` |

本方法针对真实音乐发布场景中的**“源分离提取人声 → 零样本歌声转换（SVC）音色克隆”**两阶段恶意攻击链，从零闭源复现 **ORPHEUS（USENIX Security 2026）** 并提出四项改进（编码近似 EOT、人声能量抑制、Whisper 内容编码器集成、Open-Unmix 异构双代理隔步交替）。输入 10 秒级流行音乐混音（支持 WAV/MP3/M4A/FLAC），在保持原曲听感近乎无损（SNR ≈ 24 dB）的前提下注入抗源分离且抗平台转码的不可感知对抗扰动，显著破坏黑盒 Demucs 分离人声结构并降低黑盒 Seed-VC 音色克隆相似度。

> **核心成果速览**
> - **黑盒分离穿透**：在优化阶段未见的黑盒 Demucs 上，分离人声相似度由 `0.89` 压降至 `0.11`（混音 SNR ≈ `23.9 dB`）；
> - **抗平台转码**：引入编码近似 EOT 后，经 AAC 128k 压缩的克隆相似度降幅由 `0.0261` 提升至 `0.0962`（恢复 **3.7 倍**）；
> - **完整系统部署**：已完成统一前端接入（`npm test` 6/6 & `npm run build` 通过）与华为云 Tesla T4 公网实测（API：`http://123.249.123.23:8000` · 在线试听：`http://123.249.123.23:8000/demo/` · Gradio：`http://123.249.123.23:7860/`，验收与评审期间开机在线）。

---

## 2. 论文与代码来源

- **目标论文（闭源，未公开官方源码）**：  
  *ORPHEUS: A Separation-Robust Proactive Defense for Singing Voice Conversion*, USENIX Security 2026（依据课程发放论文本地精读并从零实现）。
- **使用的开源组件与对比基线**：
  - 可微源分离代理 1：[crlandsc/bsrnn-vocals](https://huggingface.co/crlandsc/bsrnn-vocals)（BSRNN 人声分离权重）
  - 可微源分离代理 2：[sigsep/open-unmix-pytorch](https://github.com/sigsep/open-unmix-pytorch)（`umxl` 预训练模型，MIT License）
  - 说话人验证与集成编码器：[speechbrain/spkrec-resnet-voxceleb](https://huggingface.co/speechbrain/spkrec-resnet-voxceleb)（Apache-2.0）、`torchaudio` `HUBERT_BASE`、`openai/whisper-small`（MIT License）
  - 黑盒评测攻击链：[facebookresearch/demucs](https://github.com/facebookresearch/demucs)（`htdemucs`，MIT License）+ [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc)（GPL-3.0）
  - 混音对比基线：[yxlllc / AntiFake](https://github.com/WUSTL-CSPL/AntiFake)（CCS 2023，用于验证常规语音防护在音乐源分离后失效）
- **本组算法代码位置**：  
  已完整随本分支提交至 [algorithms/bit_1120240872_orpheus_protection/](algorithms/bit_1120240872_orpheus_protection/)（不含权重与大体积数据集，详见该目录下 [README.md](algorithms/bit_1120240872_orpheus_protection/README.md)）。
- **第三方许可证与引用说明**：  
  本仓库前端骨架源自 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)（原始平台说明保留于 [docs/平台原始说明.md](docs/平台原始说明.md)）；所用开源预训练权重与评测框架均遵循各自原仓库开源协议，仅用于课程科研复现与学术演示。

---

## 3. 本组实现内容

在闭源论文无官方代码的前提下，我们完整实现了 ORPHEUS 的核心算法与评测体系，并针对黑盒源分离迁移衰减与真实视频/社交平台转码失效问题提出了四项改进与系统化落地：

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 三大损失与可微心理声学约束（`L_MM` / `L_CT` / `L_ID` + 12 维 Chroma + 24 带 Bark 掩蔽） | 已完成 | [src/losses/](algorithms/bit_1120240872_orpheus_protection/src/losses/)、[src/dsp.py](algorithms/bit_1120240872_orpheus_protection/src/dsp.py)；单元测试 [tests/test_losses.py](algorithms/bit_1120240872_orpheus_protection/tests/test_losses.py) 通过 |
| Algorithm 1 优化循环 + 四项改进（Codec-EOT、人声能量抑制、Whisper 内容编码器、UMX-L 异构双代理交替） | 已完成 | [src/optimize.py](algorithms/bit_1120240872_orpheus_protection/src/optimize.py)、[src/surrogates/](algorithms/bit_1120240872_orpheus_protection/src/surrogates/)、[src/encoders/](algorithms/bit_1120240872_orpheus_protection/src/encoders/)；单元测试 [tests/test_bsrnn.py](algorithms/bit_1120240872_orpheus_protection/tests/test_bsrnn.py) 与 [tests/test_sis.py](algorithms/bit_1120240872_orpheus_protection/tests/test_sis.py) 全过 |
| 双视角黑盒攻击链评测（Demucs → Seed-VC）+ 8 信道转码鲁棒性与机理分析 + 抗净化检验 | 已完成 | [scripts/run_protected_eval.py](algorithms/bit_1120240872_orpheus_protection/scripts/run_protected_eval.py)、[scripts/channel_mechanism.py](algorithms/bit_1120240872_orpheus_protection/scripts/channel_mechanism.py)、[scripts/eval_purification.py](algorithms/bit_1120240872_orpheus_protection/scripts/eval_purification.py) |
| 统一平台 FastAPI HTTP 服务（`POST /process`、`GET /health`、CORS、24h 清理、4 项产物） | 已完成 | [service/app.py](algorithms/bit_1120240872_orpheus_protection/service/app.py)；已部署华为云 Tesla T4 并完成公网端到端实测 |
| 平台前端接入配置、样例音频与 Gradio 独立演示前端 | 已完成 | [public/methods/bit_1120240872_orpheus_protection.json](public/methods/bit_1120240872_orpheus_protection.json)、[public/samples/bit_1120240872_orpheus_protection/](public/samples/bit_1120240872_orpheus_protection/)、[frontend/app.py](algorithms/bit_1120240872_orpheus_protection/frontend/app.py)；`npm test` 与 `npm run build` 通过 |

---

## 4. 输入、输出与参数

### 输入字段

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频（`audio/*`，支持 WAV / MP3 / M4A / FLAC / OGG / AAC） | 是 | 单文件 ≤ 50 MB；后端自动经 `ffmpeg` 重采样为 44.1 kHz 单声道，**超过 10 秒自动截取前 10 秒**（与论文评测切片一致，保证 16 GB 显存零溢出） |

### 参数字段

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `preset` | `select`（字符串） | 默认 `fast`，可选 `fast` / `standard` / `umx` | 选择保护配方：`fast`（T=100，BSRNN+Codec-EOT，快速体验）；`standard`（T=300，BSRNN+Codec-EOT）；`umx`（T=300，BSRNN+UMX-L 异构双代理隔步交替，黑盒分离穿透最强） |
| `steps` | `integer`（整数，可选） | 留空按档位默认；范围 `50–500`，步长 `10` | 覆盖默认优化迭代步数；留空时自动采用所选档位默认值（后端同时兼容旧字段名 `t`） |

### 输出结果（每次成功处理返回 4 项可预览/下载产物）

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `protected.wav` | WAV (`audio`) | 注入抗源分离与抗转码扰动后的受保护音乐混音（44.1 kHz，SNR ≈ 24 dB） |
| `comparison.png` | PNG (`image`) | 6 联对比图（原曲、受保护混音、×50 放大扰动的时域波形与 0–16 kHz 时频语谱图） |
| `delta.wav` | WAV (`audio`) | 保护扰动差分音频（幅值放大 50 倍以便人耳试听扰动分布特征） |
| `report.json` | JSON (`json`) | 本次处理的量化指标报告（档位、步数、SNR_dB、delta_Linf、实际耗时与文件保留时长） |

---

## 5. 环境与安装

- **已验证环境**：
  - 华为云生产部署节点：Ubuntu 22.04 LTS，NVIDIA Driver `580.196.07`，Python `3.10.12`，PyTorch `2.6.0+cu124`，`torchaudio 2.6.0`，`fastapi` / `uvicorn` / `gradio` / `speechbrain` / `transformers` / `openunmix`
  - 实验评测节点：RTX 2080Ti 22 GB，Ubuntu Linux，Python 3.10，CUDA 12.4
  - 前端构建环境：Windows 11，Node.js `v22.14.0`，Vite `6.4.3`
- **硬件与显存需求**：
  - 推荐使用 NVIDIA GPU（实测华为云 **Tesla T4 16 GB** 或 RTX 2080Ti 22 GB，单次推理峰值显存 < 10 GB，内存 16 GB，磁盘空间 ≥ 20 GB）
- **依赖文件位置**：
  - 算法服务依赖：[algorithms/bit_1120240872_orpheus_protection/requirements.txt](algorithms/bit_1120240872_orpheus_protection/requirements.txt)
  - 容器镜像定义：[algorithms/bit_1120240872_orpheus_protection/Dockerfile](algorithms/bit_1120240872_orpheus_protection/Dockerfile)
  - 华为云一键脚本与权重清单：[deploy/huawei_deploy.sh](algorithms/bit_1120240872_orpheus_protection/deploy/huawei_deploy.sh)、[deploy/WEIGHTS_MANIFEST.md](algorithms/bit_1120240872_orpheus_protection/deploy/WEIGHTS_MANIFEST.md)
- **权重下载来源与放置位置**：
  - **百度网盘完整权重包**（`orpheus_netdisk_weights.tar.gz`，4.06 GB，含 BSRNN / ResNetSE / Seed-VC / RMVPE 权重与 5 首测试样例）：[百度网盘下载](https://pan.baidu.com/s/1TnI3XTSUK7tB-Yn_RKjtwg)，提取码 `ii8q`
  - **公开自动拉取来源**（国内设置 `export HF_ENDPOINT=https://hf-mirror.com`）：
    - `crlandsc/bsrnn-vocals`（`vocals.ckpt` 与 `hparams.yaml` 放置于 `algorithms/bit_1120240872_orpheus_protection/checkpoints/bsrnn-vocals/`）
    - `speechbrain/spkrec-resnet-voxceleb`、`openai/whisper-small`、`sigsep/umxl`、`torchaudio` `HUBERT_BASE`（首次运行自动缓存至 `~/.cache/`）
    - 默认远端参考人声已内置于 [assets/farref_voc.wav](algorithms/bit_1120240872_orpheus_protection/assets/farref_voc.wav)，无需下载完整 MUSDB18 数据集即可直接运行保护服务。

按顺序执行的算法端安装命令：

```bash
cd algorithms/bit_1120240872_orpheus_protection
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1 python3.10-venv
python3 -m venv venv && source venv/bin/activate
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 6. 启动与运行

算法配置文件位置：[public/methods/bit_1120240872_orpheus_protection.json](public/methods/bit_1120240872_orpheus_protection.json)

### 1. 启动算法 HTTP 服务（默认已在华为云配置 systemd 开机自启）

```bash
cd algorithms/bit_1120240872_orpheus_protection
source venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
uvicorn service.app:app --host 0.0.0.0 --port 8000
# 预期探活返回：{"status":"ok","cuda":true,"models_loaded":false}
curl http://127.0.0.1:8000/health
```

公网接口地址配置在 [public/methods/bit_1120240872_orpheus_protection.json](public/methods/bit_1120240872_orpheus_protection.json) 的 `adapter.endpoint`（华为云公网入口：`http://123.249.123.23:8000/process`）。

### 2. 启动前端并定位本组方法

```bash
npm install
npm run dev
```

打开终端显示的本地页面地址（如 `http://127.0.0.1:5173/`），在“方法集合”中筛选 `主动防御` 或搜索 `ORPHEUS`，点击进入方法详情页 `#/methods/bit_1120240872_orpheus_protection`。

### 3. 完成第一次真实运行

- 使用素材：本仓库内置示例 [public/samples/bit_1120240872_orpheus_protection/input_mix.wav](public/samples/bit_1120240872_orpheus_protection/input_mix.wav)（或点击页面“用样例试一试”一键载入，也可上传任意 10 秒内 WAV/MP3 混音）。
- 推荐首次参数：`preset = "fast"`，`steps` 留空（即默认 `T=100`）。
- 命令行直测等价命令：

```bash
curl -F "audio=@public/samples/bit_1120240872_orpheus_protection/input_mix.wav" \
     -F "method_id=bit_1120240872_orpheus_protection" \
     -F 'parameters={"preset":"fast"}' \
     http://123.249.123.23:8000/process
```

### 4. 结果位置、下载与文件清理

- 前端处理完成后自动展示 `protected.wav`（可在线试听）、`comparison.png`（6 联波形/语谱图）、`delta.wav`（×50 放大扰动试听）与 `report.json`（量化报告），均可直接点击下载。
- 服务端将每次请求的输出保存在 `service/files/<12位随机token>/` 目录下，可通过 `GET /files/<token>/<filename>` 跨域访问；每次调用 `/process` 时自动清理超过 **24 小时**的过期任务目录。

### 5. 其他运行入口（离线评测与 Gradio 独立演示）

```bash
# 单元测试（3 套核心测试）
python tests/test_losses.py && python tests/test_sis.py && python tests/test_bsrnn.py

# Gradio 可视化独立前端（--demo-mode 秒级预计算演示，或去掉该参数走 GPU 实时保护）
python frontend/app.py --demo-mode --port 7860
```

---

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| MUSDB18 流行混音 10s 片段 | [input_mix.wav](public/samples/bit_1120240872_orpheus_protection/input_mix.wav) | [protected.wav](public/samples/bit_1120240872_orpheus_protection/protected.wav) | `{"preset": "umx"}` | 保护前后听感几乎无差（SNR = 23.90 dB），静音段扰动被 Bark 掩蔽自动压零；但经黑盒 Demucs 分离后人声 SIS 从 `0.89` 骤降至 `0.11`，Seed-VC 音色克隆相似度显著下降 |

### 核心实验定量结果汇总（Demucs `htdemucs` → Seed-VC 黑盒攻击链，ResNetSE 说话人验证）

| 评测维度 | 核心指标 | 实测结果 |
| --- | --- | --- |
| 无防御基线对齐 | 68 片段均值 / 5 片段正式基线 | `0.5487 ± 0.2343` / `0.5785`（与原论文 `0.50–0.61` 区间一致） |
| 混音基线对比（AntiFake, CCS'23） | 经 Demucs → Seed-VC 后克隆 SIS | `0.782`（混音源分离后失效） |
| 中间环节：黑盒 Demucs 穿透 | 分离人声 SIS（越低破坏越强） | **`0.89 → 0.11`**（SNR ≈ 23.9 dB） |
| 主威胁模型（窃取受害歌手音色） | 3 次重复验证 / 5 片段均值（BSRNN + UMX 双代理） | **`0.4904 → 0.3908`（降幅 `+0.0996 ± 0.0325`，>3σ）**；5 片段 **`0.5785 → 0.4536`（−21.6%，正常基线 4 片段均降 25.2%–30.2%）** |
| 源端内容迁移视角（5 片段 × 3 次重复） | Whisper 歌词 CER 恶化 | **5/5 片段一致恶化（pooled `+0.073`）**，局部 F0 偏离 `+338` 音分 |
| 真实平台转码信道（AAC 128k） | 无 EOT 对照 vs. 编码近似 EOT 改进版 | 无 EOT 克隆相似度反弹至 `0.4941`（降幅仅 `0.0261`）→ **编码近似 EOT 压回 `0.3741`（降幅 `0.0962`，恢复 3.7 倍）** |
| 华为云 Tesla T4 公网在线实测 | `POST /process`（10s 真实混音，HTTP 200） | `preset=fast`（T=100）：耗时 **`337.5s`**、**`SNR=27.61 dB`**；`preset=umx, steps=50`：耗时 **`104.4s`**、**`SNR=30.12 dB`**；4 项产物公网下载与 CORS 均通过 |

![华为云 Tesla T4 公网端到端实测返回对比图](public/samples/bit_1120240872_orpheus_protection/live_t4_comparison.png)

---

## 8. 验证与已知限制

- **已执行测试与结果**：
  - 前端契约与构建：`node --test tests/*.test.js`（6/6 通过）、`validateManifest` 校验通过、`npm run build` 生产构建通过。
  - 算法单元测试：`tests/test_losses.py`、`tests/test_sis.py`、`tests/test_bsrnn.py` 全部通过。
  - 华为云公网端到端实测通过：
    - `GET /health`（`cuda: true`，CORS 开启）、`GET /demo/`（在线试听）与 `:7860/`（Gradio 交互页）均返回 HTTP 200；
    - 错误契约校验：非法 `preset` 返回 HTTP 400 + 顶层 `{"error": "..."}`；
    - 10s 真实音频 `POST /process` 实测数据见第 7 节主表，4 项返回产物（`protected.wav`、`comparison.png`、`delta.wav`、`report.json`）均通过公网下载与目检；
    - 显存优化：在 `src/optimize.py` 采用纯 FP32 时序解耦链式法则梯度累积（逐编码器求导释放激活图后单次过分离器反传），在 15.56 GiB 显存 Tesla T4 上实现 10 秒全长零 OOM 稳定推理。
- **接口可用性与运行时段**：
  - 部署于华为云华北-北京四 `g6.xlarge.4`（NVIDIA Tesla T4 16 GB，弹性公网 IP `123.249.123.23`，已配置 `orpheus-api.service` 与 `orpheus-ui.service` 开机自启）。
  - 因按需计费 GPU 实例受课程预算约束，**日常空闲时段处于关机状态**；课程验收与集中评审时段保持开机在线（开机约 1 分钟内自动拉起 `:8000` 与 `:7860` 服务）。
- **已知问题与局限**：
  - 完整黑盒评测主表聚焦在 Demucs + Seed-VC 与 ResNetSE 后端，其余 SVC 系统（如 HQ-SVC/NeuCo-SVC）与大规模主观 MOS 听评留作后续工作；
  - 编码近似 EOT 显著修复 AAC/MP3 128k 转码失效，但在理想无损信道下存在一定力度权衡；
  - `steps` / `T` 越大保护耗时越长，单次推理为分钟级，尚未达到流式实时处理。
- **耗时、资源需求与取消行为**：
  - 10 秒音频在华为云 Tesla T4（16 GB）上实测：`preset=umx, steps=50` 约 `104.4s`、`preset=fast`（T=100）约 `337.5s`（5 秒片段 `steps=50` 约 45–55s，适合 1 分钟现场演示）；单次 10 秒推理显存峰值约 14.96 GiB（配合 `MAX_SEC=10` 截断与 `expandable_segments:True` 零溢出）；
  - 前端点击取消会中止浏览器 HTTP 等待，但服务端当前同步执行的单次 GPU 优化循环会在该次迭代结束后自动释放显存；生成文件保留 24 小时后由服务自动清理。

---

## 9. 附加文档

- [算法配置 JSON（bit_1120240872_orpheus_protection.json）](public/methods/bit_1120240872_orpheus_protection.json)
- [算法代码目录与独立说明（algorithms/bit_1120240872_orpheus_protection/README.md）](algorithms/bit_1120240872_orpheus_protection/README.md)
- [华为云部署脚本（deploy/huawei_deploy.sh）](algorithms/bit_1120240872_orpheus_protection/deploy/huawei_deploy.sh)
- [精简权重打包清单（deploy/WEIGHTS_MANIFEST.md）](algorithms/bit_1120240872_orpheus_protection/deploy/WEIGHTS_MANIFEST.md)
- [平台原始说明文档（docs/平台原始说明.md）](docs/平台原始说明.md)
- [算法接入规范（docs/算法接入规范.md）](docs/算法接入规范.md)
- [接入自查清单（docs/接入自查清单.md）](docs/接入自查清单.md)
