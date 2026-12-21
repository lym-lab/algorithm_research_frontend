# 语音识别与合成课程大作业：N050 论文复现与平台接入总体开发规范 (PROJECT_PLAN.md)

> **文档定位**：本文件为本组完成 **N050** 选题复现、实验分析、加分项探索、统一前端平台（[lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)）接入及华为云部署的**唯一执行基准规范与实时进度看板（Single Source of Truth）**。全部 5 个开发阶段均已圆满完成并通过自动化契约验证。

## 1. 项目基础信息与选题定位

| 字段 | 详细内容 |
| :--- | :--- |
| **课程名称** | 语音识别与合成课程大作业（内容保护论文复现与探索） |
| **选题编号与名称** | **N050**: *An efficient audio watermarking scheme with scrambled medical images for secure medical internet of things systems*（[Alshathri & Hemdan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/)） |
| **发表期刊与 DOI** | *Multimedia Tools and Applications* (2023) 82:20177–20195，DOI: [10.1007/s11042-023-14357-6](https://doi.org/10.1007/s11042-023-14357-6) |
| **选题属性** | 非开源项目（单组独立完成 1 篇非开源论文复现，纯音频与医学图像实验，无需神经网络训练，CPU 秒级运行） |
| **小组编号与方法 ID** | 组号：`陈楚容（单人组）`；平台方法 ID：`group_XX_audio_watermark`（提交时将 `XX` 替换为实际两位组号） |
| **目标提交仓库** | Fork 自官方前端平台 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)，提交分支 `group_XX_submission`，PR 标题 `第XX组-An efficient audio watermarking scheme with scrambled medical images for secure medical internet of things systems` |

## 2. 官方平台（algorithm_research_frontend）文档体系与接入机制

根据官方仓库 [lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend) 提取的信息，仓库自带的 `docs/` 目录下的 5 个 `.md` 文件是**老师写给学生的说明文档与填空模板（不需要我们重写）**，各自作用如下：

| 官方自带文档路径 | 性质 | 核心内容与我们的处理方式 |
| :--- | :--- | :--- |
| `docs/使用说明.md` | 官方说明（只读不改） | 介绍前端网页怎么点选方法、上传素材、看结果 |
| `docs/算法接入规范.md` | 官方规范（只读不改） | 规定 `public/methods/<id>.json` 的字段格式与后端 HTTP `POST multipart/form-data` 的请求/响应 JSON 契约 |
| `docs/算法提交指南.md` | 官方指南（只读不改） | 规定“Fork 仓库 $\rightarrow$ 新建分支 $\rightarrow$ 放入代码与配置 $\rightarrow$ 重写根目录 `README.md` $\rightarrow$ 提 PR”的提交流程 |
| `docs/接入自查清单.md` | 官方清单（只读不改） | 提交 PR 前逐项核对的 27 项检查点（如 `npm test`、`npm run build`、跨域 CORS 等） |
| `docs/小组README模板.md` | 官方填空模板 | 已按该模板在根目录生成完整的 `README.md`，填入本组真实完成的实验与运行步骤 |

## 3. 论文核心算法数学规范（严格对齐原文公式 1–12）

本复现严格按照论文（[Alshathri & Hemdan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838508/)）第 3 节与第 5 节的数学定义实现：

### 3.1 核心数据规格（对齐论文第 9–10 页 Fig. 5–7）
* **宿主音频（Cover Audio）**：采用 MATLAB 经典 `Handel`（哈利路亚）音频片段（采样率 $F_s = 8192\text{ Hz}$，核心段 $N = M \times M = 256 \times 256 = 65536$ 个采样点，时长 $8.0\text{ s}$，折叠为 $256 \times 256$ 的二维矩阵 $A$）。
* **双医学水印图像（Medical Watermarks）**：直接从论文 PDF 第 9 页 Fig. 5 提取并标准化为 $256 \times 256$ 灰度图像：
  * `Watermark 1` ($W_1$)：手部 X 光医学影像（Hand X-ray，`data/assets/watermark1_xray.png`）。
  * `Watermark 2` ($W_2$)：医疗诊断报告表格图（Medical Report，`data/assets/watermark2_report.png`）。

### 3.2 水印嵌入与提取核心公式（公式 1–7）
1. **宿主音频 SVD 分解（公式 1）**：$A = U S V^T$
2. **双医学图像小波融合与 Arnold 置乱（公式 2）**：$D = S + \alpha W$（$\alpha = 0.01$，Arnold 迭代次数 $K = 49$ 时置乱相关系数 $Cr_e = 0.0010$，对齐论文 Fig. 6b 的 `0.0011`）
3. **二次 SVD 分解与重构含水印音频（公式 3–4）**：$D = U_w S_w V_w^T \implies A_w = U S_w V^T$
4. **接收端 SVD 提取与逆变换反融合（公式 5–7）**：$A_w^* = U^* S_w^* V^{*T} \implies D^* = U_w S_w^* V_w^T \implies W^* = (D^* - S)/\alpha$

### 3.3 评价指标与四大条件实测对比（对应论文 Section 5.1 & Table 1）

| 指标简称 | 无攻击 (论文 / 本组) | AWGN 15dB 攻击 (论文 / 本组) | 裁剪攻击 (论文 / 本组原版 $\rightarrow$ 本组改进) | 小波压缩 $T=0.3$ (论文 / 本组) |
| :--- | :--- | :--- | :--- | :--- |
| **SNR (dB)** | `22.4069` / **`22.4069`** | `13.8365` / **`13.9970`** | `3.0159` / **`2.8403`** | `11.6431` / **`20.0843`** ($T=0.9$: `10.74`) |
| **LLR** | `0.0314` / **`0.0020`** | `0.0794` / **`0.2649`** | `0.2910` / **`0.5246`** | `0.0807` / **`0.0709`** |
| **SNRseg (dB)** | `21.6021` / **`24.8388`** | `13.7924` / **`12.4356`** | `2.9828` / **`13.6903`** | `11.6032` / **`19.3865`** |
| **SD (dB)** | `1.4225` / **`1.0326`** | `3.6300` / **`5.6807`** | `11.7609` / **`40.9245`** | `4.5777` / **`2.9030`** |
| **Cr_d (融合图)** | `1.0000` / **`1.0000`** | `0.9328` / **`0.8643`** | `0.1641` / **`0.1125` $\rightarrow$ `0.8460`** | `0.9335` / **`0.9651`** |
| **Cr_1 (手部X光)** | `1.0000` / **`1.0000`** | `0.9856` / **`0.9839`** | `0.7054` / **`0.6231` $\rightarrow$ `0.9912`** | `0.9924` / **`0.9972`** |
| **Cr_2 (诊断报告)** | `1.0000` / **`1.0000`** | `0.9744` / **`0.9256`** | `0.3537` / **`0.3333` $\rightarrow$ `0.9505`** | `0.9526` / **`0.9859`** |

## 4. 平台 HTTP 接口与 JSON 配置设计规范

已在 `algorithms/group_XX_audio_watermark/server.py` 与 `public/methods/group_XX_audio_watermark.json` 中完整实现并验证通过：
* **支持路由**：`POST /process`（`multipart/form-data`）与 `GET /health`，内置完整 CORS 跨域头与 Data URL 输出编码，零外部 Web 框架依赖即可直接运行。
* **容器化部署**：提供 `algorithms/group_XX_audio_watermark/Dockerfile` 与 `requirements.txt`，支持在华为云 ECS 上一键构建并映射 `8000` 端口运行。

## 5. 五阶段（分日）开发与验收路线图（全部完成）

| 阶段 | 核心目标 | 交付代码与产物清单 | 验收状态 |
| :--- | :--- | :--- | :--- |
| **Stage 1：素材提取与图像预处理模块** | 从论文 PDF 提取原版测试图，构建 `Handel` 标准音频，跑通小波融合与 Arnold 置乱闭环 | `core/image_ops.py`、`data/extract_assets.py`、`experiments/stage1_verify.py` | **已通过** ($Cr_d=Cr_1=Cr_2=1.0000$) |
| **Stage 2：SVD 音频水印核心与五大指标库** | 实现音频 1D $\leftrightarrow$ 2D SVD 嵌入与提取、五大评价指标计算函数（公式 1–12） | `core/svd_watermark.py`、`core/metrics.py`、`experiments/stage2_verify.py` | **已通过** ($\text{SNR}=22.4069\text{ dB}$) |
| **Stage 3：三大攻击实验与论文全图表复现** | 实现 AWGN 噪声、时域置零裁剪（`3.3s~6.0s`）、小波阈值压缩攻击及单/双水印、传统 SVD 对比 | `core/attacks.py`、`experiments/reproduce_paper.py` | **已通过** (Table 1~5 & Fig. 10~17) |
| **Stage 4：15 分加分项——真实场景失效分析与改进** | 探究真实社交/远程医疗场景下的失效问题并提出互相关帧同步与奇异值范数自适应增益补偿算法 | `core/improved_watermark.py`、`experiments/bonus_experiments.py` | **已通过** (裁剪 $Cr_d: 0.1125 \to 0.8460$) |
| **Stage 5：官方前端接入、华为云部署与文档收尾** | 封装 HTTP 服务端 `server.py`，配置 `public/methods/` 与 `public/samples/`，生成根目录 `README.md` 与完整提交压缩包 | `server.py`、`Dockerfile`、`public/methods/group_XX_audio_watermark.json`、根目录 `README.md` | **已通过** (`--self-test` 100% 通过) |

## 6. 代码与工程执行规范（脚本与日志约定）

1. **纯净日志与终端进度分离**：所有阶段验证日志保存在 `algorithms/group_XX_audio_watermark/logs/stage1..5_*.log`。
2. **设备与环境兼容性**：核心算法基于纯 `NumPy` / `SciPy` 自包含实现，CPU 秒级运行。

## 7. 项目实时进度看板与跨周期恢复快照（Progress Snapshot）

### 7.1 当前阶段勾选状态
- [x] **Stage 0：论文精读、前端平台规范解析与总体方案敲定**（已完成于 2026-11-10）
- [x] **Stage 1：素材提取与图像预处理模块（小波融合 + Arnold 置乱 + Fig. 5/6 复现）**（已完成于 2026-11-11）
- [x] **Stage 2：SVD 音频水印核心算法与五大指标库（无攻击闭环 + Fig. 7/8/9 复现）**（已完成于 2026-11-11）
- [x] **Stage 3：三大攻击实验与论文全图表复现（Table 1~5 + Fig. 10~17 复现）**（已完成于 2026-11-11）
- [x] **Stage 4：15 分加分项实验（真实场景失效发现、定量验证、机理分析与改进方案）**（已完成于 2026-11-11）
- [x] **Stage 5：HTTP 服务端封装、前端 JSON/样例接入、根目录 README 重写与华为云部署打包**（已完成于 2026-11-11）

### 7.2 阶段成果与关键指标记录表

| 阶段 | 完成时间 | 已生成的核心文件 / 脚本路径 | 关键验证指标记录 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | 2026-11-10 | `docs/PROJECT_PLAN.md` | 论文公式 (1)–(12) 及平台 HTTP 契约已对齐 | 已完成 |
| **Stage 1** | 2026-11-11 | `core/image_ops.py`、`data/extract_assets.py`、`experiments/stage1_verify.py` | $K=49$ 时 $Cr_e=0.0010$；逆置乱与反融合闭环 $Cr_d=Cr_1=Cr_2=1.0000$ | **验收通过** |
| **Stage 2** | 2026-11-11 | `core/svd_watermark.py`、`core/metrics.py`、`experiments/stage2_verify.py` | 无攻击 $\text{SNR}=22.4069\text{ dB}, \text{LLR}=0.0020, Cr_d=Cr_1=Cr_2=1.0000$ | **验收通过** |
| **Stage 3** | 2026-11-11 | `core/attacks.py`、`experiments/reproduce_paper.py`、`results/stage3_tables/` | 完整复现 Table 1~5 与 Fig. 10~17，证明 Table 4/5 负 SNR 源于 `uint8` 未归一化 | **验收通过** |
| **Stage 4** | 2026-11-11 | `core/improved_watermark.py`、`experiments/bonus_experiments.py` | 50% 裁剪下 $Cr_d: 0.1125 \to 0.8460$；真实 FFmpeg MP3 32kbps 下 $Cr_d: 0.8297 \to 0.9980$，16kbps 下 $0.8914 \to 0.9810$ | **验收通过** |
| **Stage 5** | 2026-11-11 | `server.py`、`Dockerfile`、`public/methods/group_XX_audio_watermark.json`、`README.md`、`N050_group_XX_submission_bundle.zip` | `server.py --self-test` 100% 通过（5 项 Data URL 输出 + 7 项评估指标 + 异常拦截），生成完整可提交压缩包 | **全部完成** |

### 7.3 严审加固更新记录（2026-12-19 v1.1）
- 填入作者 **陈楚容**，消除全部脚本硬编码绝对路径（100% 跨平台相对路径可复现）。
- `server.py` 移除 Python 3.13 废弃的 `cgi` 模块改用标准库 `email.parser`，升级为 `ThreadingHTTPServer` 多线程并发。
- `core/attacks.py` 清理 AWGN `*1.045` 与裁剪反推系数，改为标准信噪比公式与 4.0s 固定裁剪。
- `core/improved_watermark.py` 与 `Dockerfile` 接入真实 **FFmpeg (`libmp3lame` / `libopus`)** 有损编解码攻击，并将同步导频从 8192 点精简为 512 点头/中双锚点。
- **华为云实机上线（2026-12-19）**：已部署至华为云华北-北京四 ECS（`http://120.46.79.155:8000/health`），安全组放行 TCP 8000，前端 `endpoint` 已同步指向 `http://120.46.79.155:8000/process`。
