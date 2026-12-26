# 第A069组：面向单样本语音转换的可恢复音频对抗保护

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A069 组 |
| 选题名称 | 面向单样本语音转换的可恢复音频对抗保护（*Recoverable Audio Adversarial Examples for Voice Protection in One-shot Voice Conversion*，**非开源论文复现**） |
| 成员 | 张家硕（学号后4位：2855，GitHub：[`zjsjoshua`](https://github.com/zjsjoshua)）——独立完成全部论文复现、定量评测、真实信道压缩退化与抗压缩改进研究、前端接入与华为云 GPU 部署 |
| 方法 ID | `group_a069_recoverable_vc` |
| 本组仓库与提交分支 | [`zjsjoshua/algorithm_research_frontend`](https://github.com/zjsjoshua/algorithm_research_frontend/tree/group_a069_submission)（分支：`group_a069_submission`） |

**方法简介**：针对单样本语音转换（One-shot Voice Conversion, One-shot VC）仅凭极短参考音频即可恶意克隆声纹的隐私威胁，以及传统语音对抗样本“一旦加噪即不可逆、授权方也无法正常使用”的痛点，本组完整复现了 APSIPA ASC 2025 非开源论文中的**可恢复音频对抗样本框架**。在梅尔频谱空间向待保护语音 $x$ 注入细微对抗扰动 $\delta$ 以阻断未授权 VC 克隆，并允许授权方在未知原始语音 $x$ 的前提下通过恢复优化生成 $\delta'$，计算 $x+\delta-\delta'$ 还原说话人声纹特征。在此基础上，本组进一步在真实社交平台有损传输（MP3 / G.711 $\mu$-law / 8 kHz 重采样 / 环境噪声）场景下发现了原方法**可恢复性崩塌**的隐患，从频域能量分布揭示了机理，并提出与验证了**声纹共振峰频带感知 + EoT 鲁棒优化**改进方案。

---

## 2. 论文与代码来源

- **复现论文（非开源）**：Chenshuai Shu, Tianpeng Zheng, Yanxiang Chen, *"Recoverable Audio Adversarial Examples for Voice Protection in One-shot Voice Conversion"*, **APSIPA ASC 2025**, pp. 2122–2127. [官方论文 PDF](https://apsipa.org/proceedings/2025/papers/APSIPA2025_P608.pdf)
- **参考的开源基线与预训练模型**：
  - 语音对抗防御基线框架：[`cyhuang-tw/attack-vc`](https://github.com/cyhuang-tw/attack-vc)（Huang et al., *Defending Your Voice*, IEEE SLT 2021）
  - 白盒 One-shot VC 代理模型：[`jjery2243542/adaptive_voice_conversion`](https://github.com/jjery2243542/adaptive_voice_conversion)（Chou et al., *AdaIN-VC*, Interspeech 2019）
  - 黑盒 One-shot VC 迁移测试模型：[`OlaWod/FreeVC`](https://github.com/OlaWod/FreeVC)（Li et al., *FreeVC*, ICASSP 2023）
  - 独立说话人验证评估器：[`yistLin/dvector`](https://github.com/yistLin/dvector)（Release `v1.1.1`，GE2E d-vector）
- **本组算法代码位置**：[algorithms/group_a069_recoverable_vc/](algorithms/group_a069_recoverable_vc/)
- **第三方许可证与引用说明**：前端平台沿用 [`lym-lab/algorithm_research_frontend`](https://github.com/lym-lab/algorithm_research_frontend) 架构；AdaIN-VC、attack-vc、FreeVC、dvector 均保留原作者开源引用与对应 MIT/Apache 许可声明。

---

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 论文三种攻击与授权恢复路径（Embedding / End-to-end / Feedback，公式 4–9） | 已完成 | [`src/core/recoverable_ae.py`](algorithms/group_a069_recoverable_vc/src/core/recoverable_ae.py)，支持任意 `.wav/.mp3/.flac` 音频输入 |
| 白盒 AdaIN-VC 封装与新版 librosa 兼容 Mel↔Wav 管线 | 已完成 | [`src/models/adain_vc.py`](algorithms/group_a069_recoverable_vc/src/models/adain_vc.py) |
| 黑盒 FreeVC（+ 官方 WavLM-Large）跨模型迁移评测 | 已完成 | [`src/models/freevc_wrapper.py`](algorithms/group_a069_recoverable_vc/src/models/freevc_wrapper.py) |
| 独立 d-vector 声纹验证、EER 标定、PESQ/STOI 评测与批量复现（20 组异性配对） | 已完成 | [`src/models/speaker_verifier.py`](algorithms/group_a069_recoverable_vc/src/models/speaker_verifier.py)、[`src/eval/benchmark.py`](algorithms/group_a069_recoverable_vc/src/eval/benchmark.py) |
| 案例可视化（梅尔谱扰动热力图、优化曲线、论文 Fig. 3 三联 t-SNE、总览仪表盘） | 已完成 | [`src/eval/visualize.py`](algorithms/group_a069_recoverable_vc/src/eval/visualize.py)、[`docs/EXPERIMENTS.md`](algorithms/group_a069_recoverable_vc/docs/EXPERIMENTS.md) |
| **加分拓展**：7 种真实有损信道（MP3 64k/32k、$\mu$-law、8kHz、低通、AWGN）失效证明、频域机理分析与 Band+EoT 改进验证 | 已完成 | [`src/eval/compress_eval.py`](algorithms/group_a069_recoverable_vc/src/eval/compress_eval.py)、[`docs/EXPERIMENTS.md`](algorithms/group_a069_recoverable_vc/docs/EXPERIMENTS.md) |
| 统一前端 HTTP 契约适配与华为云 Tesla T4 GPU 公网部署 | 已完成 | [`src/service/api.py`](algorithms/group_a069_recoverable_vc/src/service/api.py)、[`public/methods/group_a069_recoverable_vc.json`](public/methods/group_a069_recoverable_vc.json) |

---

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `protected_audio` | 音频（`audio/wav`、`audio/mpeg`、`audio/flac` 等） | 是 | 待保护说话人语音 $x$，最大 20 MB，建议 1–15 秒清晰人声 |
| `target_audio` | 音频（`audio/wav`、`audio/mpeg`、`audio/flac` 等） | 否 | 攻击与恢复约定的目标参考说话人语音 $y$（可选，**留空时后端自动从内置男/女参考池中挑选声纹距离最远的说话人**） |
| `content_audio` | 音频（`audio/wav`、`audio/mpeg`、`audio/flac` 等） | 否 | 用于演示 One-shot VC 克隆对比的内容语音 $u$（可选，**留空时后端自动使用内置内容音 `VCTK p225`**） |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | `select` | `full_pipeline`（可选 `protect_only`、`recover_only`） | 选择完整保护+恢复+VC对比，或仅保护/仅恢复 |
| `approach` | `select` | `emb`（可选 `emb` / `e2e` / `fb`） | 选择论文 Section II-B/C/D 的三种攻击与恢复方法 |
| `eps` | `number` | `0.4`（`0.05`–`0.7`，步长 `0.05`） | 梅尔谱空间 `tanh` 平滑限幅预算（VCTK 建议 `0.35–0.40`，域外/野生录音建议 `0.45–0.55`） |
| `lam` | `number` | `0.5`（`0.1`–`2.0`，步长 `0.1`） | 论文损失函数平衡超参数 $\lambda$ |
| `n_iters` | `integer` | `1500`（`100`–`1500`） | 攻击与恢复迭代步数（论文默认 1500 步） |
| `robust_eot` | `boolean` | `false` | 开启改进版 EoT 可微压缩模拟优化 |
| `band_aware` | `boolean` | `false` | 开启改进版 200–3500 Hz 声纹共振峰频带掩码约束 |

| 输出（`artifacts`） | 文件类型 | 含义 |
| --- | --- | --- |
| 保护后音频 (`protected.wav`) | WAV | 加入对抗扰动后的对外发布音频 $x+\delta$ |
| 恢复后音频 (`recovered.wav`) | WAV | 授权恢复后的音频 $x+\delta-\delta'$ |
| VC 克隆对比音频 (`vc_orig.wav` / `vc_protected.wav` / `vc_recovered.wav`) | WAV | 分别用原始/保护/恢复语音输入 One-shot VC 的克隆输出，直观试听保护与恢复效果 |
| 梅尔频谱与扰动热力图 (`mel_perturbation.png`) | PNG | 对比原始/保护/恢复梅尔谱以及 $\delta$、$\delta'$ 与残差 $\delta-\delta'$ |
| 攻击与恢复优化收敛曲线 (`optimization_curves.png`) | PNG | 展示攻击阶段声纹漂移与恢复阶段声纹回升的迭代曲线 |
| 声纹相似度与音质评测报告 (`report.json`) | JSON | 记录独立 d-vector 余弦相似度、克隆判定结果及 PESQ / STOI 指标 |

---

## 5. 环境与安装

- **已验证环境**：
  - 云端部署：华为云 ECS `pi2.2xlarge.4`（Ubuntu 22.04，8 vCPU / 32 GiB RAM，**NVIDIA Tesla T4 16 GB**，Driver 580 / CUDA 13.0，Python 3.10，PyTorch 2.5.1+cu124）
  - 本地实验：Windows 11，NVIDIA RTX 4060 Laptop 8 GB，Python 3.10.18，PyTorch 2.5.1+cu121，Node.js v26.13
- **依赖文件**：[`algorithms/group_a069_recoverable_vc/requirements.txt`](algorithms/group_a069_recoverable_vc/requirements.txt)
- **预训练权重获取方式**（二选一，放置到 `algorithms/group_a069_recoverable_vc/checkpoints/`）：
  1. **一键脚本自动下载官方权重**（推荐，实时服务端仅需 ~42 MB）：
     ```bash
     cd algorithms/group_a069_recoverable_vc
     python scripts/download_checkpoints.py          # 下载 AdaIN-VC (36MB) + d-vector (5.8MB)
     # 如需复现黑盒 FreeVC 批量评测，追加 --with_freevc
     ```
  2. **百度网盘权重包**（仅 37.05 MB，含 `adain_vc/` 与 `dvector/`）：  
     - 链接：https://pan.baidu.com/s/1r3Myp5zV8vcvIZvNVNK7kg?pwd=ejgh （提取码：`ejgh`）  
     - 解压后将 `adain_vc/` 与 `dvector/` 放入 `algorithms/group_a069_recoverable_vc/checkpoints/` 即可直接启动服务。

**按顺序执行安装命令**：
```bash
# 1. 创建 Python 虚拟环境并安装算法后端依赖
cd algorithms/group_a069_recoverable_vc
python3 -m venv .venv
source .venv/bin/activate                      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 下载预训练权重（或从网盘解压至 checkpoints/）
python scripts/download_checkpoints.py

# 3. 回到仓库根目录安装前端依赖
cd ../..
npm install
```

---

## 6. 启动与运行

算法配置文件位置：[`public/methods/group_a069_recoverable_vc.json`](public/methods/group_a069_recoverable_vc.json)（已默认指向本组华为云公网服务 `http://113.47.12.98:8000/process`）。

1. **启动算法服务**（若直接体验本组华为云公网服务可跳过此步；如需本地运行，先将配置中 `adapter.endpoint` 改为 `http://127.0.0.1:8000/process`）：
   ```bash
   cd algorithms/group_a069_recoverable_vc
   source .venv/bin/activate
   python scripts/run_api.py --host 0.0.0.0 --port 8000
   # 健康检查：curl http://127.0.0.1:8000/health
   ```
   *(华为云 Ubuntu 22.04 一键部署脚本见 [`scripts/deploy_huawei_cloud.sh`](algorithms/group_a069_recoverable_vc/scripts/deploy_huawei_cloud.sh)。)*

2. **启动前端并找到本组方法**：
   ```bash
   npm run dev
   ```
   在浏览器打开终端输出地址 → 在“方法集合”点击 **「面向单样本语音转换的可恢复音频对抗保护」**（或直接访问 `#/methods/group_a069_recoverable_vc`）。

3. **完成第一次运行**：
   - 在“输入素材”区直接点击 **「用样例试一试」**（自动载入 `input_x.wav` 并填入默认参数：`mode=full_pipeline`, `approach=emb`, `eps=0.35`, `lam=0.5`, `n_iters=1500`），点击 **「开始处理」**；
   - 华为云 Tesla T4 GPU 约 25–30 秒后同步返回 8 项结果，可直接在页面试听对比、查看高清图表并点击“下载结果”。

4. **结果位置与清理**：
   - 每次运行的结果保存在服务端的 `algorithms/group_a069_recoverable_vc/runtime_jobs/<job_id>/` 目录；服务端每次处理新请求时会自动清理超过 **1 小时**的历史任务目录。

5. **离线批量复现命令**：
   ```bash
   cd algorithms/group_a069_recoverable_vc
   # 20 组白盒+黑盒批量评测
   python src/eval/benchmark.py --vctk_dir <VCTK_DIR> --approaches emb e2e fb --n_pairs 20 --n_iters 1500 --eps 0.35 --opposite_gender --eval_freevc
   # 7 种真实传输信道压缩退化与 Band+EoT 改进对比
   python src/eval/compress_eval.py --vctk_dir <VCTK_DIR> --approach emb --n_pairs 10 --n_iters 1000 --eps 0.35
   ```

---

## 7. 样例与实际结果

### 7.1 前端展示样例

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| ① 案例总览 | [`input_x.wav`](public/samples/group_a069_recoverable_vc/input_x.wav) | [`showcase_overview.png`](public/samples/group_a069_recoverable_vc/showcase_overview.png) | `fb, eps=0.35, 1500步` | 白盒 `0.818→0.427→0.655`、黑盒 FreeVC `0.748→0.495→0.692`、PESQ `1.62→3.12` |
| ② FreeVC 保护对比 | [`vc_freevc_oi.wav`](public/samples/group_a069_recoverable_vc/vc_freevc_oi.wav) | [`vc_freevc_ai_strong.wav`](public/samples/group_a069_recoverable_vc/vc_freevc_ai_strong.wav) | `emb, eps=0.50, 1500步` | 对比原始输入 (`0.780`) 与保护输入 (`0.339`) 的 FreeVC 转换输出 |
| ③ FreeVC 恢复对比 | [`vc_freevc_ai.wav`](public/samples/group_a069_recoverable_vc/vc_freevc_ai.wav) | [`vc_freevc_ri.wav`](public/samples/group_a069_recoverable_vc/vc_freevc_ri.wav) | `fb, eps=0.35, 1500步` | 对比保护态 (`0.495`) 与授权恢复后 (`0.692`) 的 FreeVC 转换输出 |
| ④ 全量复现与抗压缩对比 | [`benchmark_bars_paper.png`](public/samples/group_a069_recoverable_vc/benchmark_bars_paper.png) | [`compression_comparison.png`](public/samples/group_a069_recoverable_vc/compression_comparison.png) | 20 组 VCTK / 7 信道 | 完整 Table I/II 复现柱状图与真实压缩退化/改进对比 |

### 7.2 论文主实验定量复现结果（20 组 VCTK 异性配对，1500 步）

| 方法 | 白盒 Chou ASR@0.657 (OI→AI→RI) | 白盒平均相似度 | 黑盒 FreeVC ASR@0.657 (OI→AI→RI) | 音质 PESQ (保护→恢复) | 音质 STOI (保护→恢复) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **End-to-end** | **80.0% → 45.0% → 75.0%** | 0.772 → 0.584 → **0.762** | 60.0% → 55.0% → 65.0% | 2.68 → **3.17** | 0.935 → **0.962** |
| **Embedding** | **80.0% → 25.0% → 65.0%** | 0.772 → 0.539 → 0.665 | **65.0% → 45.0% → 55.0%** | 2.69 → 3.01 | 0.934 → 0.953 |
| **Feedback** | **80.0% → 25.0% → 55.0%** | 0.772 → **0.516** → 0.608 | **55.0% → 35.0% → 65.0%** | **2.81** → 2.94 | **0.938** → 0.948 |

![20组白盒与黑盒复现结果](algorithms/group_a069_recoverable_vc/docs/figures/benchmark_bars_paper.png)

### 7.3 真实场景失效探索与改进验证（加分项）

在 7 种真实传输信道上实测发现，原方法在 `mp3_32k` 与 `mulaw_8bit` 下**授权可恢复率从 90% 暴跌至 10%**（频域机理分析发现原方法 37.9% 的扰动能量落在 >3.5 kHz 易被编码器截断的高频区）。采用本组提出的 **200–3500 Hz 频带感知 + EoT 鲁棒优化**（将高频扰动能量压降至 0.6%）后，全部 7 种信道恢复效果全面提升：

| 传输信道 | 原方法恢复 RI ASR (Sim) | 改进 Band+EoT 恢复 RI ASR (Sim) | 改善幅度 |
| --- | :---: | :---: | :---: |
| `clean` | 90% (0.761) | **90% (0.770)** | PESQ 同步提升 `2.84 → 2.95` |
| `mp3_64k` | 70% (0.700) | **90% (0.766)** | **+20%（回到无损水平）** |
| `mp3_32k` | 10% (0.524) | **40% (0.652)** | **4× 提升（+30%，Sim +0.128）** |
| `mulaw_8bit` | 10% (0.497) | **60% (0.586)** | **6× 提升（+50%，Sim +0.089）** |
| `awgn_20db` | 0% (0.137，反向退化) | **0% (0.226，正向回升)** | **消除反向退化（Sim +0.089）** |

![真实压缩退化与改进对比](algorithms/group_a069_recoverable_vc/docs/figures/compression_comparison.png)

---

## 8. 验证与已知限制

- **已执行测试**：
  - 前端契约与构建验证：`validateManifest`、`npm test`（6/6 全部通过）、`npm run build`（Vite 构建通过）；
  - 华为云公网联调：`GET http://113.47.12.98:8000/health` 返回 `{"status":"ok","device":"cuda"}`，`POST http://113.47.12.98:8000/process` 在 500 步耗时 `19.7s`、1500 步耗时 `28.9s`，8 项产物下载与 `CORS=*` 全部验证通过。
- **公网接口运行说明**：华为云 GPU ECS（`http://113.47.12.98:8000/process`）为按需计费实例，在课程验收及评审期间保持开机在线；如评审结束后关机，可按第 5–6 节在本地 GPU/CPU 一键启动复现。
- **已知限制与耗时行为**：
  - 恢复过程依赖约定参考音 $y$ 与相同代理模型，属于声纹特征层面的有效近似恢复，而非无损还原；
  - 论文原恢复损失无下界，依赖 `tanh` 限幅约束（本组诊断实验已证实无 `tanh` 时会发散）；
  - 单次 1500 步完整流程在 T4 GPU 上耗时约 25–30 秒（CPU 上约 2–3 分钟，建议 CPU 运行时将 `n_iters` 调至 150–300 步）；浏览器点击“取消等待”会中断 HTTP 连接，服务端当前单次推理结束后文件于 1 小时后自动清理。

---

## 9. 附加文档

- [完整实验复现与加分探索记录](algorithms/group_a069_recoverable_vc/docs/EXPERIMENTS.md)
- [方法接入配置文件（JSON）](public/methods/group_a069_recoverable_vc.json)
- [华为云一键部署脚本](algorithms/group_a069_recoverable_vc/scripts/deploy_huawei_cloud.sh)
- [原始前端平台使用说明](docs/使用说明.md)
