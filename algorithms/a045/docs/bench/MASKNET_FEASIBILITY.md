# MaskNet(A,P) 专项可行性评估

- 评估日期：2026-11-27
- 范围：只做仓库/论文核查、方法梳理、冻结梯度验证、CPU 单步基准与最低成本方案；**未训练、未下载数据集、未租 GPU、未修改正式实验、未影响 A095**。
- 目标：判断论文核心方法 `MaskNet(A,P)` 是否具备“冻结 A/P、只训轻量路由器”的最低成本复现条件。

---

## 0. 结论摘要

| 问题 | 结论 |
|---|---|
| 论文 `MaskNet(A,P)` 权重是否存在 | **不存在**。作者 GitHub 只有 1 个 Release，历史 `masknet.pt` 是 `MaskNet_AT_P` 历史路由器；当前 HEAD 的 Hugging Face 权重是另一个 presence-only 模型，不是 A/P 路由器 |
| 完整训练代码是否存在 | **不存在**。历史 `train_mask.py` 是三行占位；HEAD 只有推理/评测；没有路由器损失、优化器或训练循环 |
| 论文是否公开结构与训练流程 | **部分公开**：Eq.5 路由式、Eq.6–9 损失、A/P 冻结、quiet/reg 常数、train-clean、Gaussian 训练信道；**架构尺寸、λ、优化器、batch、lr、步数、噪声 SNR、初始化均未公开** |
| 能否冻结 A/P 只训路由器 | **能**。论文明确 A/P embedder 与 detector 冻结；本机 CPU 单步前向+反向已跑通，两个 mask 通道都有梯度 |
| 现有数据/CPU 是否够小规模训练 | **够 pilot，不够论文全量**。现有 300 条校准片段/30 说话人可做 24/6 分割 pilot；CPU 单步约 0.48–0.63 s（4–6 s、batch=1），10k–30k 步约数小时；论文级 train-clean 全量需 GPU 才现实 |
| 主要风险 | 论文配方缺失导致只能做“独立重实现”；P 通道梯度弱；历史权重饱和不能当初始化；30 说话人易过拟合；不能声称论文数值或 1% FPR |

**一句话结论**：`MaskNet(A,P)` 的**机制复现**在现有 CPU、数据和官方 A/P 权重上可行，最低成本 pilot 约 1–3 天、0 GPU；但**论文级数值复现不可行**，因为作者没有发布论文路由器权重与训练配方，且当前数据只有 dev-clean，不是论文的 train-clean/test-clean 协议。

---

## 1. 作者仓库、历史提交、Release 与补充材料

### 1.1 GitHub 仓库现状（2026-11-27 核查）

| 项 | 结果 |
|---|---|
| 仓库 | `eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing` |
| HEAD | `640465b727dbf671fc967841a7c3fea96070738e`，2026-11-07，`Update MaskNet inference and evaluation` |
| 分支 | 只有 `main` |
| tag | 只有 `v0.2.0-latent600`（`cebe3e65262795be0e392a993b3eda501b0b4718`，2026-09-19） |
| Release | 只有 1 个：`v0.2.0-latent600` |
| 提交总数 | 6 个（`0bd35f8` → `640465b`） |
| arXiv | v3 只有代码链接；未发现 ancillary/supplementary 文件 |
| 作者其他仓库 | GitHub 用户 `eer000` 只有这一个仓库 |
| 作者 Hugging Face | 只有 `eeryyq/MaskNet` 一个模型 |

### 1.2 当前 HEAD 不是论文的 A/P 路由器

HEAD 已改为 **单水印 presence 包**，证据如下：

- `README.md`：*“MaskNet embeds a watermark in speech and detects its presence with a fixed key. The model combines an audio embedder, a shared evidence encoder, a temporal masking readout and a native keyed readout.”*
- `model/model.json`：`format = masknet-presence-inference-v3`；`query_ids = ["presence", "native_mean"]`；只有一个 16-bit `key_bits`；没有 A/P 两路 mask，也没有 `m_A/m_P` 输出。
- 代码中没有 PerTh/AudioSeal 引用，也没有双残差复用；HEAD 目录是 `src/masknet_watermark/`，不是历史 `src/audioseal_st/`。
- Hugging Face `eeryyq/MaskNet` 的三个权重合计 **775,244,364 B（约 739 MiB）**：`MaskNet_embedding.pt`（484,785,222 B）、`MaskNet_evidence.pt`（289,996,921 B）、`MaskNet_readout.pt`（462,221 B）；模型卡注明组件来自 **AlignMark + SpeechTokenizer**，不是 AudioSeal/PerTh。
- `presence_inference.py` 显式要求 CUDA：非 `cuda` 设备直接 `raise ValueError`。

**判定**：HEAD 的 `MaskNet` 是另一个 presence-only 模型，不能提供论文 `MaskNet(A,P)` 的 A/P 路由权重，也不能直接用于本项目的 A+P 复用实验。

### 1.3 历史版本 `v0.2.0-latent600`

历史 tag 才是与论文形状相关的代码线：

- `cebe3e6:src/audioseal_st/models.py` 定义了 `MaskNet`：`Conv1d(1→C,k) → ReLU → … → Conv1d(C→2,k)`，输出两通道 mask；`configs/masknet.json` 为 `channels=32, layers=3, kernel_size=15, activation=sigmoid`，参数量 **16,866**。
- `cebe3e6:src/audioseal_st/evaluate.py:142` 只有：
  ```python
  waves['MaskNet_AT_P'] = x + m[:, :1] * da + m[:, 1:2] * dp
  ```
  即只实现 `MaskNet(A_T,P)` 的历史应用，**没有** 论文主方法 `MaskNet(A,P)` 的代码路径。
- `train_mask.py` 全文是占位：
  ```python
  """Placeholder for the manuscript-aligned MaskNet training recipe."""
  raise SystemExit('Not implemented: manuscript-aligned MaskNet training recipe and validated weights are pending. Network and checkpoint-based evaluation are available.')
  ```
- Release 资产 `masknet.pt` 只有 **70,749 B**，SHA-256 `58e35d1840029f306b6534134d75352f6c06b4765a3c167a2b4db72bc7867991`；Release 正文称其为 *“historical sigmoid router”*，明确不是论文验证权重。
- 历史 `train.py` 只训练 AudioSeal 适配（`A_T`），不训练路由器；`masknet.pt` 不随 `A_T` 重训。

**判定**：历史发布提供了路由器**类定义与推理复用式**，但没有论文 `MaskNet(A,P)` 的权重或训练配方；`masknet.pt` 只能作为“历史 sigmoid 路由器诊断”，不能当论文权重。

### 1.4 Release 资产清单

| 资产 | 字节 | 用途 |
|---|---:|---|
| `generator.pt` | 58,770,103 | step-600 适配 AudioSeal 生成器（`A_T`） |
| `detector.pt` | 34,623,725 | step-600 适配 AudioSeal 检测器（`A_T`） |
| `initial_generator.pt` | 58,769,568 | 适配训练初始化 |
| `proxy.pt` | 6,699,085 | SpeechTokenizer 代理网络 |
| `masknet.pt` | 70,749 | 历史 `MaskNet_AT_P` 路由器，**未随 A_T 重训** |
| `SHA256SUMS` | 396 | 校验和 |

没有 `MaskNet(A,P)` 权重，也没有训练代码/训练日志/训练配置。

### 1.5 论文补充材料

arXiv v3 的 `Code, Data, Media` 只给出 GitHub 仓库链接；未发现 supplementary PDF、训练配置、超参表或额外权重。论文正文也没有披露训练硬件、时长、显存或 checkpoint 选择方法。

---

## 2. 论文方法梳理

### 2.1 输入、输出与路由

论文 §III-B2：

- 输入：单路原始载波波形 \(x \in \mathbb{R}^{L}\)（时域）。
- 冻结的 A/P embedder 预先生成两路残差 \(\delta_A, \delta_P\)。
- 轻量 1D-CNN 从载波 \(x\) 预测**样本级**两通道 mask：
  \[
  m_A, m_P \in \mathbb{R}^{L}
  \]
- 复用式（Eq.5）：
  \[
  \tilde{x} = x + m_A \odot \delta_A + m_P \odot \delta_P
  \]
- 与历史代码 `x + m[:, :1] * da + m[:, 1:2] * dp` 逐项对应；但历史代码只把 `da` 设为 `A_T` 的残差，论文主方法应使用官方 A 的残差。

### 2.2 损失函数

论文 Eq.6：

\[
\mathcal{L} = \mathcal{L}_{det} + \lambda_w \mathcal{L}_{wav} + \lambda_q \mathcal{L}_{quiet} + \lambda_r \mathcal{L}_{reg}
\]

- \(\mathcal{L}_{wav}\)：融合音频与干净音频的波形 MSE。
- \(\mathcal{L}_{quiet}\)（Eq.7）：
  \[
  e_{b,\ell}=\frac{1}{513}\sum_{k=-256}^{256}|x_{b,\ell+k}|
  \]
  \[
  q_{b,\ell}=\frac{\max(0,0.01-e_{b,\ell})}{0.01}
  \]
  \[
  \mathcal{L}_{quiet}=\frac{1}{BL}\sum_{b,\ell}(m_{A,b,\ell}+m_{P,b,\ell})q_{b,\ell}
  \]
  即 513 样本包络、0.01 幅度阈值；静音区抑制两路 mask。
- \(\mathcal{L}_{reg}\)（Eq.8）：
  \[
  \mathcal{L}_{reg}=0.001\,\mathbb{E}[m_A]+0.1\,\mathbb{E}[m_P]
  \]
  对 P mask 的惩罚更重。
- \(\mathcal{L}_{det}\)（Eq.9）：
  \[
  \mathcal{L}_{det}=\lambda_A \mathrm{BCE}(p_A,y_A)+\lambda_P(1-\mathbb{E}[c_P])
  \]
  在**加性高斯噪声之后**计算；A 用平衡 BCE，P 用非取整 decoder confidence。
- 论文只明确 \(\lambda_r=1\)；\(\lambda_A,\lambda_P,\lambda_w,\lambda_q\) 均未给数值。

### 2.3 训练流程

| 项 | 论文公开内容 |
|---|---|
| 训练数据 | LibriSpeech **train-clean**；测试说话人与训练说话人不交叠 |
| 冻结 | A 和 P 的 embedder 与 detector **全部冻结** |
| 训练信道 | 只有加性高斯噪声；离散 codec/tokenizer **不进入 MaskNet 梯度路径** |
| 优化对象 | 只有路由器（轻量 1D-CNN） |
| 评测 | TPR@1%FPR；14 个条件；每格约 2,620 对正/负样本；test-clean + Common Voice 24.0 en-AU |
| 目标数值 | MaskNet(A,P) Overall **0.88**，SNR **25.36 dB**；Parallel A+P Overall **0.75**，SNR **15.20 dB** |

### 2.4 论文未披露、必须自行设计的细节

- 路由器层数、通道数、kernel、激活函数、参数量；
- 训练片段长度（4 s/6 s/其他）、batch size、采样策略；
- 优化器、学习率、调度、训练步数/epoch、梯度裁剪；
- \(\lambda_A,\lambda_P,\lambda_w,\lambda_q\)；
- 高斯噪声 SNR 分布/课程；
- A 的负样本采样比例；P 是否使用负样本；
- 路由器初始化（尤其最后一层 bias）与 mask 初值；
- P confidence 的参数化（raw/clamp/sigmoid）与梯度处理；
- 阈值选择协议（论文在同一评测池上联合扫描；本项目正式实验使用独立校准，二者不可混用）；
- 训练硬件、显存、时长、checkpoint 选择；
- 论文 `MaskNet(A,P)` 权重未发布。

---

## 3. 冻结 A/P、只训路由器：可行性验证

### 3.1 组件可用性

| 组件 | 本项目状态 | 用途 |
|---|---|---|
| AudioSeal 官方生成器/检测器 | 已有 `weights/converted/*.pt`，CPU 可运行 | 论文主方法 A 路 |
| PerTh 生成器/decoder | 已有 `perth` 1.0.1，250k step checkpoint，CPU 可运行 | 论文主方法 P 路 |
| 历史 `MaskNet` 类 | `history-cebe3e6/src/audioseal_st/models.py` | 可复用路由器结构 |
| 历史 `masknet.pt` | 70,749 B，32/3/15 sigmoid，16,866 参数 | 只作诊断/对照，不作论文权重 |
| `A_T` | step-600 适配权重 | 只用于 `MaskNet(A_T,P)` 案例；**不用于主方法** |

### 3.2 梯度路径

论文要求 A/P 冻结但梯度要穿过两个 detector 回到路由器。实际实现要点：

- **A 路**：`AudioSealDetector.forward(x)` 返回 `(presence_softmax, message)`；取 `presence[:, 1, :]` 做 BCE。该路径可微。
- **P 路**：不能直接用公开的 `PerthImplicitWatermarker.get_watermark()`——它会 `.detach().cpu().numpy()`、`.round()`，并且用 librosa 做不可微重采样。训练时必须绕过：
  ```python
  y32 = torchaudio.functional.resample(y_16k, 16000, 32000)
  mag, _ = perth_net.ap.signal_to_magphase(y32)
  cP = perth_net.decoder(mag[None])[0]
  ```
  `decoder.forward` 内部对 `magmask(magspec.detach())` 做了 detach（只影响 mask 分支），主 confidence 路径仍可反传到 `y_16k`。
- **残差预计算**：\(\delta_A,\delta_P\) 由冻结 embedder 生成，可先 `torch.no_grad()` 缓存；训练每步只需路由器 + 两个 detector 的前向/反向。
- **采样率**：A 在 16 kHz；PerTh 原生 32 kHz。P 的检测路径必须做可微 16k→32k 重采样；这是论文未展开、但实现上必须处理的细节。

### 3.3 CPU 单步实测（无优化器、无参数更新）

使用现有 `data/bench/test/5694-64029-0028.wav`，4 threads，`torch.autograd.grad` 只计算梯度、不调用 `optimizer.step()`：

| 初始化 | 片段 | forward | forward+grad | 峰值 RSS | mask A/P 均值 | 残差 SNR | 最终层通道梯度 A/P |
|---|---:|---:|---:|---:|---:|---:|---:|
| 随机 | 4 s | 0.289 s | **0.477 s** | 1,011.5 MB | 0.511 / 0.501 | 20.28 dB | 3.82 / 0.593 |
| 历史 ckpt | 4 s | 0.312 s | **0.542 s** | 1,048.0 MB | 0.998 / 1.000 | 14.27 dB | 0.0283 / 2.35e-5 |
| 随机 | 6 s | 0.364 s | **0.631 s** | 1,178.9 MB | 0.511 / 0.501 | 20.34 dB | 2.63 / 0.343 |
| 历史 ckpt | 6 s | 0.390 s | **0.625 s** | 1,182.4 MB | 0.998 / 1.000 | 14.34 dB | 0.0421 / 1.87e-6 |

解读：

1. **只训路由器在 CPU 上可行**：单步 0.48–0.63 s（batch=1，含 A/P 两个 detector 的反向），1.0–1.2 GB 峰值内存；8 vCPU / 15 GiB 机器足够做小规模训练。
2. **两个通道都有梯度**：随机初始化时 A 通道梯度 2.63–3.82，P 通道 0.34–0.59；P 通道比 A 弱约 6–8 倍，训练时需要损失平衡与监控。
3. **历史权重不能当初始化**：历史 `masknet.pt` 两通道饱和在约 0.998/1.000，P 通道最终层梯度只有 1.9e-6–2.3e-5；从它开始训练几乎学不动，且输出 SNR 14.3 dB，接近 Parallel 的 15.2 dB，远离论文 MaskNet 的 25.36 dB。
4. 表中梯度是**单样本、单种子、单步**结果，不是训练吞吐或收敛性证明；实际训练还需数据加载、随机裁剪、验证与 checkpoint，预算应按 1–2 s/step 留余量。

### 3.4 结论

- 论文“冻结 A/P、只训路由器”的设定在工程上成立；
- CPU 足以支撑**机制验证与 pilot**；
- 历史 checkpoint 只能作为负结果/对照，不能作为论文权重或训练起点；
- 论文数值复现仍受配方缺失与数据差异限制。

---

## 4. 现有数据与算力

### 4.1 现有数据（只读，未下载）

| 划分 | 片段 | 说话人 | 总时长 | 用途 |
|---|---:|---:|---:|---|
| 测试正例 | 30 | 10 | 252.7 s | 只做最终测试，不参与训练/调参 |
| 测试负例 | 100 | 10 | 846.3 s | 最终 FPR；与测试正例同说话人 |
| 校准负例 | 300 | 30 | 2,858.9 s | 可切 24 训练 / 6 验证说话人 |
| 合计 | 432 | 40 | 3,957.9 s（约 66 min） | 现有 dev-clean 资源 |

- 数据来源：LibriSpeech **dev-clean**，不是论文的 train-clean/test-clean + Common Voice。
- 测试说话人与校准说话人无交集；测试正/负例共享 10 个测试说话人。
- 现有数据足够做“说话人分离”的小规模 pilot，但不足以训练论文级通用路由器。

### 4.2 Pilot 预算

建议切分：

- 训练：24 个校准说话人 × 10 条 = **240 条**；
- 验证：6 个校准说话人 × 10 条 = **60 条**；
- 测试：10 个测试说话人 × 3 条正例 + 10 条负例 = **130 条**，只在最后评一次。

训练配置（自设，不是论文值）：

- 片段：4 s 随机裁剪；batch 2–4；路由器 32/3/15 sigmoid（历史配置参考）；
- 优化器：AdamW，lr 1e-3，cosine decay，grad clip 1.0；
- 步数：10k–30k；每 1k 步验证；
- 残差缓存：300 条 × 4 s × 2 路 × float32 ≈ **147 MiB**；
- 时间：按 0.5–1.0 s/step 估算，10k 步约 **1.4–2.8 h**，30k 步约 **4–8 h**；
- 内存：单进程 1–2 GB；batch 4 建议按 4–6 GB 预留；
- 磁盘：代码/权重/日志 <1 GB；现有 21 GB 可用。
- 总人力：协议与代码 1 天 + pilot 1–2 天 + 评测/报告 0.5 天。

### 4.3 论文全量预算（估算，不是实测）

- LibriSpeech train-clean-100：约 **6.3 GB / 100 h / 2.85 万条 / 251 说话人**；可放入当前 21 GB 磁盘。
- train-clean-360：约 **23 GB**，超过当前 21 GB 可用空间，不能直接下载。
- 按 0.5 s/step、2.85 万条/epoch 估算：**约 4 h/epoch**；10 epoch 约 40 h，50 epoch 约 200 h（8 天+）。这是 CPU 上的下界，实际数据加载/验证会更慢。
- 论文未披露训练步数/硬件/时长，无法从论文推算 GPU 小时或费用；任何 GPU 预算必须先做 1 GPU-hour 基准，不能凭空报价。
- 结论：**CPU 适合 pilot，不适合论文全量训练；论文级复现建议 GPU，但需另行批准与预算。**

### 4.4 是否“确实需要 GPU”

- 机制验证 / 小规模 pilot：**不需要**。现有 8 vCPU、15 GiB 内存足够。
- 论文级 train-clean 全量 + 14 条件评测：**需要**。CPU 虽能跑，但时间以天/周计，且当前数据协议不匹配。
- 因此本轮不建议租 GPU；先把 pilot 的梯度、mask 行为和 SNR/检测权衡跑清楚，再决定是否扩大。

---

## 5. 已公开 vs 需要自行设计

| 项目 | 论文/仓库公开 | 需要自行设计 | 影响 |
|---|---|---|---|
| 路由式 Eq.5 | ✅ 两通道样本级 mask | — | 低 |
| 路由器类型 | ✅ 轻量 1D-CNN | 层数/通道/kernel/激活 | 高 |
| 路由器初始化 | ❌ | 最后一层 bias、mask 初值 | 高（历史权重饱和） |
| A/P 冻结 | ✅ | — | 低 |
| A 残差 | ✅ 官方 AudioSeal | 消息固定策略 | 低 |
| P 残差/置信度 | ✅ PerTh decoder confidence | 可微路径、采样率、confidence 参数化 | 中 |
| 训练损失结构 | ✅ Eq.6–9 | \(\lambda_A,\lambda_P,\lambda_w,\lambda_q\) | 高 |
| quiet/reg 常数 | ✅ 513/0.01；0.001/0.1；\(\lambda_r=1\) | — | 低 |
| 检测损失细节 | ✅ 高斯噪声后计算；A BCE、P confidence | 负样本比例、P 是否用负样本、BCE 用概率还是 logit | 中高 |
| 高斯噪声 | ✅ 加性高斯 | SNR 分布/课程 | 高 |
| 训练数据 | ✅ train-clean | 本项目只有 dev-clean；切分/采样 | 高 |
| 优化器/学习率/batch/步数 | ❌ | 全部 | 高 |
| 片段长度 | ❌ | 4 s/6 s | 中 |
| 评测阈值 | ✅ TPR@1%FPR 定义 | 用论文同池扫描还是本项目独立校准 | 高（影响可比性） |
| 权重 | ❌ | 必须自训 | 决定性 |
| 硬件/时长 | ❌ | 需实测 | 中 |

**结论**：即使训练成功，也只能称为“**论文方法的独立重实现 + 小规模机制验证**”，不能称为“论文 MaskNet(A,P) 复现”或“论文数值复现”。

---

## 6. 最低成本核心方法复现方案

### 6.1 目标

在现有 CPU、现有 dev-clean 数据、官方 A/P 权重上，验证：

1. 路由器能否学到**非饱和、随内容变化**的两通道 mask；
2. 相比 Parallel A+P，能否在**检测不显著变差**的前提下提高 SNR/质量；
3. 这种收益是否只是“静音门控”，还是真正的 A/P 自适应分配。

### 6.2 阶段与门槛

#### Phase 0：协议与代码（0 GPU，约 1 天）

- 写死数据切分：24 校准说话人训练 / 6 校准说话人验证 / 10 测试说话人最终测试；
- 固定 A/P 权重哈希、消息、采样率、片段长度、随机种子；
- 实现训练脚本：残差缓存、路由器、Eq.6–9、可微 P 路径、验证与 checkpoint；
- 单元测试：输出长度、mask 范围、两通道梯度非零、无 NaN、音频有限；
- 不启动训练。

**门槛**：单步 `autograd.grad` 两通道梯度均 >1e-6；P 路径不是 `.detach()` 后的常数。

#### Phase 1：单批过拟合（0 GPU，约 0.5–1 h）

- 2–4 条训练片段，200–500 步，batch 2；
- 监控 total/A/P/wav/quiet/reg、mask 均值/标准差、SNR、A/P 分数；
- 目标：loss 明显下降，mask 不饱和，输出无削波/NaN。

**门槛**：两个 mask 通道都发生可测变化；P 通道梯度未消失；SNR 不低于 Parallel 太多。

#### Phase 2：小规模 pilot（0 GPU，约 0.5–1 天）

- 240 条训练片段、60 条验证片段，4 s 随机裁剪，batch 2–4，10k–30k 步；
- 每 1k 步验证：A/P/Any 检测分数、SNR、PESQ/STOI、mask 统计；
- 记录每个 checkpoint，按验证集选择，不碰测试集。

**门槛**：验证集 mask 标准差 >0.03，且饱和比例（>0.99 或 <0.01）不过高；SNR 相对 Parallel 提升 ≥3 dB，同时 Any TPR 下降不超过 5 个百分点。若达不到，停止并记录负结果。

#### Phase 3：独立测试（0 GPU，约 0.5 天）

- 冻结路由器；在 30 测试正例 + 100 测试负例上评 6 个现有条件（NA/MP3/OPUS/GN20/RS8/LP3400）；
- 阈值只用校准说话人拟合；测试只评一次；
- 对照：Parallel_A_P、历史 `MaskNet_AT_P`、PA-TFM（独立实现）、固定静音门控基线；
- 报告原始分数、TPR/FPR、Wilson/说话人 cluster 区间；**不声称 TPR@1%FPR**。

**关键对照**：固定静音门控（mask = 语音活动 gate）是必须的。如果学习路由器只相当于 VAD，那么论文的“自适应路由”没有被证明；如果它能在相同 gate 之外进一步降低 P 残差/提高检测，才算机制上有增量。

#### Phase 4：是否扩大（需另批）

- 只有 Phase 2/3 显示“非饱和 mask + SNR 增益 + 检测不崩”才考虑 train-clean-100；
- 需要下载约 6.3 GB 数据、可能租 GPU；本轮不执行；
- 扩大前先做 1 GPU-hour 基准，再报预算。

### 6.3 资源汇总

| 资源 | Pilot | 论文全量 |
|---|---|---|
| GPU | 0 | 建议 1 张（型号/时长未知，需基准） |
| CPU | 现有 8 vCPU，4–6 threads | 多核/GPU |
| 内存 | 2–6 GB | 论文未披露 |
| 磁盘 | <1 GB（含残差缓存） | train-clean-100 约 6.3 GB；360 不可行 |
| 时间 | 1–3 天，10–30 CPU-hours | 数天–数周（估算） |
| 费用 | 0（现有服务器） | 未知；不得凭空报价 |

### 6.4 成功与失败判据

**成功（pilot 级）**：

- 两通道 mask 非饱和、随输入变化；
- 相对 Parallel，验证集 SNR 提升 ≥3 dB；
- Any TPR 不显著下降（≤5 pp），或检测分数有提升；
- 质量指标不出现明显崩坏（PESQ/STOI 不显著低于 Parallel）；
- 优于固定静音门控基线，才可谈“自适应路由”增量。

**失败（应停止并记录）**：

- P 通道梯度消失或 mask 饱和（均值 >0.99、方差近 0）；
- SNR 提升仅来自整体压低 mask，检测同步崩；
- 路由器利用 detector 伪影，PESQ/听感明显变差；
- 验证集过拟合，测试集无收益；
- 无法在 30 说话人上稳定复现，需更多数据/正则。

### 6.5 风险表

| 风险 | 可能性 | 影响 | 缓解 |
|---|---|---|---|
| 论文配方缺失，无法对齐数值 | 高 | 高 | 只称独立重实现；所有自设值登记；不做论文数值声明 |
| P 通道梯度弱（比 A 弱 6–8 倍） | 中高 | 高 | 损失平衡、监控通道梯度、P 专属 warmup/权重 |
| 历史权重饱和，不能初始化 | 高 | 高 | 随机初始化；最后一层 bias 扫描；不使用历史 ckpt 作为起点 |
| 路由器学到 detector 伪影/质量崩 | 中 | 高 | 波形/quiet 损失、PESQ/STOI、听测、mask 正则 |
| 30 说话人过拟合 | 高 | 中 | 24/6 说话人分割、早停、数据增强；测试集完全隔离 |
| 评测过 claim（1% FPR） | 中 | 高 | 只用独立校准；报告区间；30 正/100 负不报 1% FPR |
| CPU 全量训练过慢 | 高 | 中 | 只做 pilot；全量前评估 GPU |
| HEAD/HF 模型身份混淆 | 低 | 高 | 明确 HEAD 是 presence-only；不用于 A/P |
| dev-clean 与论文 train-clean 域差异 | 高 | 中 | 标注数据边界；可选后续 train-clean-100 |

---

## 7. 不可声称的结论

1. **不能**声称已复现论文 `MaskNet(A,P)` 权重或训练配方；作者没有发布。
2. **不能**把历史 `masknet.pt` 或 HEAD Hugging Face 的 presence 模型当作论文路由器。
3. **不能**声称论文 Table I 的 0.88 Overall 或 Table III 的 25.36 dB SNR。
4. **不能**在 30 正例/100 负例上声称 TPR@1%FPR；负例不足，且测试说话人只有 10 位。
5. **不能**声称完成了论文 5 系统 × 14 条件 benchmark；本项目只有 6 条件、8 变体、30 条测试。
6. **不能**把“静音门控带来的 SNR 提升”写成“自适应 A/P 路由被验证”；必须与固定 gate 基线对照。
7. **不能**把 pilot 的 dev-clean 结果外推为论文 train-clean/test-clean + Common Voice 的结论。

---

## 8. 证据与复现

### 8.1 本轮新增文件

- 报告：`docs/bench/MASKNET_FEASIBILITY.md`
- 单步探针：`scripts/bench/masknet_feasibility_probe.py`
- 证据：`evidence/bench/masknet_feasibility/probe_random_4s.json`、`probe_historical_4s.json`、`probe_random_6s.json`、`probe_historical_6s.json`
- 证据校验：`evidence/bench/masknet_feasibility/checksums.sha256`

### 8.2 复现命令

```bash
cd algorithms/a045

./.venv/bin/python scripts/bench/masknet_feasibility_probe.py \
  --init random --seconds 4 --threads 4 \
  --out evidence/bench/masknet_feasibility/probe_random_4s.json

./.venv/bin/python scripts/bench/masknet_feasibility_probe.py \
  --init historical --seconds 4 --threads 4 \
  --out evidence/bench/masknet_feasibility/probe_historical_4s.json

./.venv/bin/python scripts/bench/masknet_feasibility_probe.py \
  --init random --seconds 6 --threads 4 \
  --out evidence/bench/masknet_feasibility/probe_random_6s.json

./.venv/bin/python scripts/bench/masknet_feasibility_probe.py \
  --init historical --seconds 6 --threads 4 \
  --out evidence/bench/masknet_feasibility/probe_historical_6s.json

cd evidence/bench/masknet_feasibility && sha256sum -c checksums.sha256
```

### 8.3 探针的性质

- 只做前向和 `torch.autograd.grad`，**没有 optimizer、没有 `optimizer.step()`、没有保存权重**；
- 使用固定音频、固定种子、20 dB 训练噪声；
- 损失权重是**临时值**（除论文明确给出的 reg 系数外），不是论文配方；
- 结果只回答“CPU 能否反传、两个通道是否有梯度、单步成本多少”，不回答“训练能否收敛”。

---

## 9. 最终判断

- **机制层面**：可行。A/P 官方权重可用，冻结后只训 16,866 参数级路由器在 CPU 上单步可反传，两个 mask 通道有梯度。
- **论文级复现层面**：不可行（本轮条件下）。缺论文权重、缺训练配方、缺 train-clean 全量数据；现有 dev-clean 只能做缩小 pilot。
- **最低成本建议**：先做 Phase 0/1（协议 + 单批过拟合），再决定是否投入 Phase 2（24/6 说话人、10k–30k 步、约 0.5–1 天 CPU）。不要直接下载 train-clean 或租 GPU。
- **最重要的科学对照**：固定静音门控基线；否则无法区分“论文说的自适应路由”与“把静音处的水印关掉”。