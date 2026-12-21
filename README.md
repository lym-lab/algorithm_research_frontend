# 陈楚容（学号：1820241073，单人提交）：An efficient audio watermarking scheme with scrambled medical images for secure medical internet of things systems (N050)

## 1. 小组与项目

| 信息 | 本组填写 |
| :--- | :--- |
| 组号 / 组队形式 | 单人提交（姓名：**陈楚容**，学号：`1820241073`） |
| 选题名称 | **N050**: *An efficient audio watermarking scheme with scrambled medical images for secure medical internet of things systems*（[Alshathri & Hemdan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/)） |
| 成员 | **陈楚容**（学号：`1820241073`，独立完成：论文算法复现、攻击与加分项实验、前端接口接入、华为云部署与文档撰写） |
| 方法 ID | `chenchurong_n050_audio_watermark`（配置文件：`public/methods/group_XX_audio_watermark.json`） |
| 本组仓库与提交分支 | Fork 自 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)，分支 `group_XX_submission` |
| 华为云部署地址 | `http://120.46.79.155:8000/health`（处理接口：`http://120.46.79.155:8000/process`，华为云华北-北京四 ECS 已上线） |

本项目复现并改进了一种面向智慧医疗物联网（MIoT）安全传输的双医学图像音频后置水印方案（[Alshathri & Hemdan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/)）。该方法首先通过二维离散小波融合（2D-DWT Wavelet Fusion）将两张医学灰度图像（手部 X 光影像与医疗诊断报告）合并为单张高容量融合水印，接着采用二维 Arnold 猫脸变换进行像素置乱加密，最后利用双层奇异值分解（SVD）将加密水印微扰嵌入宿主音频矩阵的奇异值中。

在此基础上，针对真实远程医疗与社交语音传输（如**真实 FFmpeg `libmp3lame` MP3 有损压缩**及**音频时域裁剪/丢包**）导致的奇异值能量收缩偏置与帧同步偏移问题，本项目提出了**轻量双锚点互相关帧同步（512 点）+ 奇异值范数自适应增益补偿**改进方案：在保持无攻击听觉质量不变（$\text{SNR} = 22.41\text{ dB}$）的前提下，将 50% 突发裁剪（4.0s 后置零）下的融合水印恢复相关系数 $Cr_d$ 从原论文的 `0.1125` 提升至 **`0.8460`**（提升 7.5 倍），将真实 FFmpeg 32 kbps MP3 压缩下的 $Cr_d$ 从 `0.8297` 提升至 **`0.9980`**（在线实测 `0.8294` $\to$ **`0.9978`**；16 kbps 下从 `0.8914` 提升至 **`0.9810`**）。

## 2. 论文与代码来源

- **论文名称、作者、年份与论文链接**：
  Samah Alshathri, Ezz El-Din Hemdan (2023). *An efficient audio watermarking scheme with scrambled medical images for secure medical internet of things systems*. Multimedia Tools and Applications, 82(13): 20177–20195. DOI: [10.1007/s11042-023-14357-6](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1007%2Fs11042-023-14357-6) | PubMed Central 全文：[PMC9838508](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/)
- **使用的 baseline/开源项目及版本或提交链接**：
  本选题属于**非开源论文复现项目**（原论文使用 MATLAB 进行仿真且未公开源码）。本项目基于论文第 3 节与第 5 节的公式 (1)–(12) 使用 Python（`NumPy` + `SciPy`）从零完整实现了全套算法、攻击套件与评测基准。**本算法为纯数学矩阵与信号处理方案，无外部神经网络权重文件依赖。**
- **本组算法代码位置或源码仓库及版本链接**：
  位于本仓库 `algorithms/group_XX_audio_watermark/` 目录下。
- **第三方许可证与引用说明**：
  前端工程遵循 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend) 原始许可协议；论文方法引用自 Springer Nature / PMC Open Access Subset ([PMC9838508](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/))。

## 3. 本组实现内容

| 功能模块 | 完成状态 | 实现位置与验证方式 |
| :--- | :--- | :--- |
| **原版医学图像提取与标准 Handel 音频构建** | 已完成 | `algorithms/group_XX_audio_watermark/data/extract_assets.py`（从论文 PDF 第 9 页 Fig. 5 提取原图） |
| **纯 NumPy 二维小波融合/反融合与 Arnold 置乱** | 已完成 | `algorithms/group_XX_audio_watermark/core/image_ops.py`（验证脚本：`experiments/stage1_verify.py`） |
| **双层 SVD 音频水印嵌入提取与五大客观指标库** | 已完成 | `algorithms/group_XX_audio_watermark/core/svd_watermark.py`、`core/metrics.py`（验证脚本：`experiments/stage2_verify.py`） |
| **论文三大攻击与 Table 1~5、Fig. 10~17 完整复现** | 已完成 | `algorithms/group_XX_audio_watermark/core/attacks.py`、`experiments/reproduce_paper.py` |
| **加分项：真实 FFmpeg MP3 压缩/裁剪失效分析与改进** | 已完成 | `algorithms/group_XX_audio_watermark/core/improved_watermark.py`、`experiments/bonus_experiments.py` |
| **统一前端多线程 HTTP 服务接入与华为云公网部署** | 已完成 | `algorithms/group_XX_audio_watermark/server.py`、`public/methods/group_XX_audio_watermark.json`、`Dockerfile` |

## 4. 输入、输出与参数

### 4.1 输入素材 (`inputs`)

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| :--- | :--- | :--- | :--- |
| `host_audio` | 音频 (`audio/wav`) | 是 | 承载医学水印的宿主音频（推荐 $\ge 65536$ 采样点，采样率 $8192\text{ Hz}$，不超过 25 MB） |
| `watermark_img1` | 图像 (`image/png`, `image/jpeg`) | 是 | 第一张待保护医学图像（如手部 X 光片，服务端自动标准化为 $256\times 256$ 灰度图） |
| `watermark_img2` | 图像 (`image/png`, `image/jpeg`) | 是 | 第二张待保护医疗报告图像（如诊断表格单，服务端自动标准化为 $256\times 256$ 灰度图） |

### 4.2 算法参数 (`parameters`)

| 参数字段 | 类型 | 默认值与范围 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `alpha` | `number` | 默认 `0.01`（范围 `0.001` ~ `0.2`） | 控制奇异值微扰嵌入强度 $\alpha$，论文标准值为 `0.01` |
| `arnold_iter` | `number` | 默认 `49`（范围 `1` ~ `120`） | 二维 Arnold 猫脸置乱加密迭代次数密钥（$K=49$ 时置乱相关系数 $Cr_e=0.0010$，对齐论文 Fig. 6b） |
| `wavelet_type` | `select` | 默认 `"haar"`（可选 `"haar"`, `"db2"`, `"sym2"`） | 双医学图像二维小波融合与反融合所用的正交小波基 |
| `attack_type` | `select` | 默认 `"none"`（可选 `"none"`, `"awgn"`, `"cropping"`, `"compression"`, `"mp3_real"`） | 在线模拟信道攻击（无攻击、标准高斯白噪声、4.0s 后 50% 裁剪、小波压缩、真实 FFmpeg MP3 有损压缩） |
| `attack_param` | `number` | 默认 `15.0`（范围 `-25.0` ~ `128.0`） | AWGN 下代表信噪比 dB；小波压缩下代表阈值 $T \in [0, 0.9]$；真实 MP3 压缩下代表码率 kbps |
| `mode` | `select` | 默认 `"paper_original"`（可选 `"paper_original"`, `"improved_robust"`） | 切换“论文原版算法”与“改进算法（轻量双锚点帧同步 + 奇异值范数自适应增益补偿）” |

### 4.3 输出结果 (`artifacts` & `message`)

严格遵循 `docs/算法接入规范.md`，每次 `POST /process` 返回摘要 `message`（含核心指标数值）及 6 项通过 `GET /files/<run_id>/<filename>` 提供的标准 `artifacts` 结果文件：

| 结果文件 (`filename`) | 类型 (`kind`) | 含义说明 |
| :--- | :--- | :--- |
| `watermarked_audio.wav` | `audio` | 嵌入双医学图像后的加密含水印音频（若开启攻击则为经过攻击后的待提取音频） |
| `fused_and_scrambled_preview.png` | `image` | 小波融合水印图、Arnold 置乱加密图与提取融合图的三联对比图（对应论文 Fig. 6 / Fig. 8） |
| `extracted_watermark_1.png` | `image` | 接收端经反融合恢复出的医学影像水印 1（手部 X 光片 $W_1^*$） |
| `extracted_watermark_2.png` | `image` | 接收端经反融合恢复出的医疗报告水印 2（诊断报告单 $W_2^*$） |
| `audio_waveform_spectrogram.png` | `image` | 宿主音频与处理后音频的时域波形及功率谱密度对比图（对应论文 Fig. 7 / Fig. 11 / Fig. 13 / Fig. 15） |
| `metrics_report.json` | `json` | 完整定量评估指标与本次运行参数记录（含 `SNR`、`SNRseg`、`LLR`、`SD`、`Cre`、`Crd`、`Cr1`、`Cr2`） |

## 5. 环境与安装

- **已验证的操作系统与环境**：Ubuntu 22.04 LTS / macOS / Windows 11，Python 3.10–3.14（零废弃 `cgi` 依赖，原生 `email.parser` + `ThreadingHTTPServer`），Node.js 22 LTS，推荐安装 `ffmpeg`（用于真实 MP3/Opus 压缩测试，华为云环境已预装；未安装时自动回退至内置 DSP 模拟）。
- **硬件要求**：纯数学矩阵与信号处理算法，**无需 GPU**，普通 CPU 单次推理耗时 `< 0.5 秒`，全套论文实验复现耗时 `< 7 秒`。
- **依赖文件位置**：`algorithms/group_XX_audio_watermark/requirements.txt`（仅需 `numpy`、`scipy`、`Pillow`、`matplotlib`）。

按顺序执行以下命令完成安装：

```bash
# 1. 安装 Python 算法后端依赖（若仅体验已上线的华为云接口可跳过此步）
pip install -r algorithms/group_XX_audio_watermark/requirements.txt

# 2. 安装前端平台依赖
npm install
```

## 6. 启动与运行

### 6.1 启动 Python 算法后端服务（本地或华为云）

```bash
# 自检接口契约（验证 multipart 解析、无攻击、裁剪改进、真实 FFmpeg MP3 与异常参数拦截）
python3 algorithms/group_XX_audio_watermark/server.py --self-test

# 启动多线程 HTTP 算法服务（默认监听 http://0.0.0.0:8000/process）
python3 algorithms/group_XX_audio_watermark/server.py
```

若部署在华为云 ECS 上，可使用已预装 `ffmpeg` 的 Docker 镜像一键启动：

```bash
cd algorithms/group_XX_audio_watermark
docker build -t n050-audio-watermark .
docker run -d --name n050-server --restart always -p 8000:8000 n050-audio-watermark
```

### 6.2 启动前端并体验本组方法

```bash
npm run dev
```

打开浏览器访问前端地址，进入 `#/methods/chenchurong_n050_audio_watermark`：
1. 可直接点击内置的 **“样例 1：无攻击标准复现”** 查看预生成的输入输出效果。
2. 也可点击 **“用样例试一试”**（或手动上传自定义 WAV 音频与任意 PNG/JPEG 图片），保持默认参数（`alpha=0.01`, `arnold_iter=49`）点击 **“开始处理”**，前端将直接调用华为云公网服务，约 `0.3 秒` 后即可在线试听含水印音频、预览 4 张结果图像并下载 `metrics_report.json`。

- **算法配置文件位置**：[public/methods/group\_XX\_audio\_watermark.json](https://www.google.com/search?q=public%2Fmethods%2Fgroup_XX_audio_watermark.json)
- **离线一键复现全部论文图表与加分项实验命令**（全部脚本均采用相对路径，任意工作目录可直接运行）：

```bash
python3 algorithms/group_XX_audio_watermark/experiments/stage1_verify.py
python3 algorithms/group_XX_audio_watermark/experiments/stage2_verify.py
python3 algorithms/group_XX_audio_watermark/experiments/reproduce_paper.py
python3 algorithms/group_XX_audio_watermark/experiments/bonus_experiments.py
```

## 7. 样例与实际结果

| 样例场景 | 输入素材路径 | 输出素材路径 | 核心复现参数 | 实测指标与观察重点 |
| :--- | :--- | :--- | :--- | :--- |
| **无攻击标准复现 (Table 1)** | [handel.wav](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fhandel.wav)<br>[watermark1\_xray.png](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fwatermark1_xray.png)<br>[watermark2\_report.png](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fwatermark2_report.png) | [watermarked\_handel.wav](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fwatermarked_handel.wav)<br>[extracted\_watermark1.png](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fextracted_watermark1.png)<br>[extracted\_watermark2.png](https://www.google.com/search?q=public%2Fsamples%2Fgroup_XX_audio_watermark%2Fextracted_watermark2.png) | `alpha=0.01`, `K=49`, `wavelet=haar`, `attack=none` | **$\text{SNR}=22.41\text{ dB}$**（以论文基准标定量纲后固定参数），$\text{LLR}=0.0020$，$Cr_d=Cr_1=Cr_2=1.0000$ |
| **标准 AWGN 15 dB 攻击 (Table 1)** | 同上 | [fig10\_reproduced.png](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Fresults%2Fstage3_figures%2Ffig10_reproduced.png) | `attack=awgn`, `attack_param=15.0` | $\text{SNR}=14.00\text{ dB}$，$Cr_d=0.8707$，$Cr_1=0.9849$，$Cr_2=0.9298$ |
| **50% 突发裁剪对比 (4.0s 后置零)** | 同上 | [stage4\_bonus\_realworld\_improvement.png](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Fresults%2Fstage4_bonus%2Fstage4_bonus_realworld_improvement.png) | `attack=cropping`, `mode=paper_original` vs `improved_robust` | 原方法因奇异值收缩偏置 $Cr_d$ 跌至 `0.1125`；**改进算法恢复至 $Cr_d=0.8460, Cr_1=0.9895, Cr_2=0.9403$** |
| **真实 FFmpeg MP3 32/16 kbps 对比** | 同上 | [stage4\_bonus\_realworld\_improvement.png](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Fresults%2Fstage4_bonus%2Fstage4_bonus_realworld_improvement.png) | `attack=mp3_real`, `attack_param=32` / `16` | 32 kbps：原方法 $Cr_d=0.8294 \to$ **改进 $0.9978$**（离线扫频 `0.8297` $\to$ `0.9980`）；16 kbps：`0.8914` $\to$ **`0.9810`** |

## 8. 验证与已知限制（严谨性说明）

- **实际执行过的测试与结果**：
  已完成 Stage 1 ~ Stage 5 全流程自动化验证（详见 `algorithms/group_XX_audio_watermark/logs/` 下全部日志文件），论文 Table 1~5 与 Fig. 5~17 全部完成定量与可视化复现，`server.py --self-test` 100% 通过；并在官方前端页面上连接华为云公网服务完成了全部 5 种攻击模式（无攻击、AWGN 15 dB、50% 裁剪原版/改进对比、真实 FFmpeg 32 kbps MP3 原版/改进对比、小波压缩 + `db2` 小波基）及自定义外部图片上传的端到端实测。
- **原论文方法固有局限与复现说明**：
  1. **半盲/非盲密钥与反融合依赖**：原论文 SVD 提取过程属于半盲架构，接收端需要发送端提供正交矩阵 $U_w, V_w^T$ 与原始奇异值对角阵 $S$；同时，由于等权小波线性融合 $F = 0.5W_1 + 0.5W_2$ 在数学上是欠定方程，接收端反融合（Anti-wavelet fusion）还原单张医学图像时依赖于发送端保留的子带参考信息。这一高密钥开销是原论文方案在真实医疗物联网大规模部署中的核心瓶颈，后续研究可考虑采用频带正交分离或盲水印架构加以替代。
  2. **水印幅值量纲标定说明**：由于原论文未公开源码与水印像素归一化预处理细节，本项目在无攻击条件下以论文 Table 1 的 $\text{SNR} \approx 22.41\text{ dB}$ 标定水印嵌入幅值量纲，随后在**固定该量纲参数不变**的前提下完成了所有攻击扫描与对比实验。
  3. **前端接口同步封装说明**：为满足课程统一前端平台单次 `POST /process` 的同步评测契约，`server.py` 将嵌入、可选攻击与提取串接在同一次 HTTP 请求中返回可视化对比；底层算法模块 `core/svd_watermark.py` 与 `core/improved_watermark.py` 中的嵌入（`embed_*`）和提取（`extract_*`）函数在代码架构上完全解耦。
- **耗时与资源需求**：
  单次 HTTP 请求处理耗时约 `0.25 ~ 0.50 秒`（纯 CPU），内存占用 `< 150 MB`；服务端严格按 `docs/算法接入规范.md` 通过 `GET /files/<run_id>/<filename>` 提供 6 项跨域结果文件（内存中采用 LRU 缓存保留最近 15 次运行结果，自动淘汰过期条目，不残留任何临时磁盘文件）。

## 9. 附加文档

- [项目总体开发规范与实时进度看板 (PROJECT\_PLAN.md)](https://www.google.com/search?q=docs%2FPROJECT_PLAN.md)
- [Stage 1 图像小波融合与 Arnold 置乱验证日志](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Flogs%2Fstage1_verification.log)
- [Stage 2 SVD 音频水印与五大指标验证日志](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Flogs%2Fstage2_verification.log)
- [Stage 3 论文 Table 1\~5 与 Fig. 10\~17 完整复现日志](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Flogs%2Fstage3_verification.log)
- [Stage 4 加分项真实 FFmpeg MP3 与裁剪改进验证日志](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Flogs%2Fstage4_bonus_verification.log)
- [Stage 5 多线程 HTTP 接口契约自检日志](https://www.google.com/search?q=algorithms%2Fgroup_XX_audio_watermark%2Flogs%2Fstage5_server_verification.log)
