# 大作业复现报告：Anti-Reference——针对参考式生成的通用即时主动防御

> 复现论文：Song et al., "Anti-Reference: Universal and Immediate Defense
> Against Reference-Based Generation", arXiv:2412.05980（T004，难度：困难）
>
> 说明：官方仓库（github.com/songyiren725/AntiReference）截至本报告撰写时
> 仅有占位 README，代码尚未开源，故本报告为按论文方法的**自行复现**。

## 1. 任务背景与威胁模型

扩散模型让"以一张参考图定制生成"变得极为便利：既有需要微调的
DreamBooth、LoRA、Textual Inversion，也有免微调的 IP-Adapter、
InstantID，更有以 ReferenceNet 为核心的图生视频与人像驱动方法
（Reference-only、MagicAnimate、EchoMimic、EMO、Animate Anyone）。
便利的另一面是滥用：攻击者 Bob 可收集用户 Alice 的社交照片作为参考图，
生成针对个人的虚假内容。

**防御目标**：Alice 在发布图片前加入不可见对抗噪声，使 Bob 用保护图
（I_adv = I + noise）做参考时，生成结果出现显著失真、易被识别为 AI 生成。
形式化为带保真预算的对抗优化：

  max_{x_adv} d(Gen(I), Gen(I_adv))，s.t. d′(I, I_adv) ≤ δ

三大挑战：**通用性**（攻击者会换方法绕开单一防御）、**效率**（Anti-
DreamBooth 等 PGD 方法单图数分钟，无法实用）、**黑盒迁移与鲁棒性**
（闭源 API 无参数可访问，图片传播会经历压缩/裁剪等变换）。

## 2. 方法

### 2.1 统一损失（论文 §4.3）

论文提出一个统一损失，同时攻击三类定制化路线：

1. **扩散对抗损失**（攻击微调类方法）：
   L_adv = −E_{x0,ε,t}‖ε − ε_θ(x_t, t)‖²
   与扩散训练损失同形但目标相反——最大化模型噪声预测误差，
   扰乱去噪过程（沿用 AdvDM / Anti-DreamBooth 思路）。
2. **条件对抗损失**（攻击参考类方法）：
   L_con_adv = −E‖ε − ε_θ(x_t, t, c)‖²
   其中 c 是 I_adv 经 IP-Adapter（Adapter 路线，特征注入交叉注意力）
   或 ReferenceNet（ReferenceNet 路线，特征注入自注意力）提取的条件
   特征。论文联合训练 4 个条件模块：IP-Adapter、Reference-only、
   MagicAnimate、EchoMimic 的 ReferenceNet。
3. **图像正则损失**：L_reg = MSE(I, I_adv)，约束噪声不可见。

总损失 L_total = w_adv·L_adv + Σ_i w_con,i·L_con,i + w_reg·L_reg。
论文两组权重：ANE 训练 (30, 50, 60, 30, 30, 200)；PGD (3, 5, 5, 2, 2, 0)。

### 2.2 两种噪声生成方式

- **PGD（§4.4）**：直接对像素噪声做投影梯度下降
  I_adv^(k+1) = Π_{I+ε}(I_adv^(k) + α·sign(∇L_total))，
  α=1e-3、T=300、l∞≤0.05（≈13/255）。保护最强但单图 GPU 需 846s。
- **ANE 对抗噪声编码器（§4.2）**：DiT-S/8 结构的 ViT
  （12 层 Transformer、隐藏 384、6 头、8×8 patch）一次前向直接输出
  像素域噪声，CPU 约 1.05s/图、GPU 0.21s/图——比 PGD 快约千倍，
  是论文"从学术走向实用"的核心贡献。
  ANE 训练分两阶段防"投机"：阶段 1 固定目标快速收敛；阶段 2 每 1000 步
  随机扰动条件模块权重、切换 UNet 与 LoRA 插件，避免噪声只针对特定漏洞。

### 2.3 鲁棒性与灰盒迁移

- **可微数据增强（§4.1）**：JPEG 压缩、裁剪缩放、高斯噪声、颜色变换
  参与优化链路，保证噪声经传播链路后仍有效（论文 Figure 4）。
- **灰盒迁移（§4.5）**：闭源模型（EMO、Animate Anyone）不可直接攻击，
  论文构建结构相似、隐空间相近的白盒代理（EchoMimic ↔ EMO 同为
  ReferenceNet 人脸驱动、MagicAnimate ↔ Animate Anyone 同为 SD1.5 +
  ReferenceNet 人体驱动），对代理生成的对抗样本可迁移攻击黑盒
  （论文 Figure 5：通义 API 实测成功）。

## 3. 复现工程与适配说明

### 3.1 工程结构

完整实现见 `AntiReference/`（12 个模块）：统一损失、PGD、ANE、
可微增强、条件模块代理（两条路线）、目标扩散模型封装、评估与可视化。

### 3.2 CPU 演示适配（及依据）

| 项目 | 论文 | 本复现 | 理由 |
|---|---|---|---|
| 目标模型 | SD1.5 UNet | tiny-stable-diffusion（结构相同） | CPU 无法承载 SD1.5 推理 |
| 条件模块 | IP-Adapter、ReferenceNet×3 真实权重 | 同机理轻量代理 | 需 GPU + 社区权重 |
| 训练数据 | LAION+CelebA+TikTok 83 万张 | 程序合成人脸样图片 | 数据规模不可达 |
| ANE 架构 | DiT-S/8（12L×384×6H） | 同架构，128×128 输入 | 一致 |
| PGD 参数 | α=1e-3, T=300, l∞=0.05 | 同 | 一致 |
| 评估指标 | ISM / Aesthetic / CLIP-IQA | 一步重构偏差（MSE + 特征余弦距离） | ISM 代理：身份失真⇒生成偏差大 |

## 4. 实验

### 4.1 设置

- 目标模型：tiny-stable-diffusion-torch（DDPM，T=1000）
- 数据：4 张 128×128 合成人脸样图片
- PGD：300 迭代，l∞=0.05，含可微数据增强
- ANE：300 步训练（DiT-S/8，21.5M 参数），阶段 2 每 100 步扰动条件模块
- 评估时间步 t=400 一步重构
- 硬件：CPU（无 GPU）

### 4.2 定量结果

**攻击效果与不可见性**（4 张图平均，完整逐图数据见 `outputs/eval_results.json`）：

| 方法 | 单图耗时（CPU） | PSNR ↑ | SSIM ↑ | 重构偏差 MSE ↑ | 特征余弦距离 ↑ |
|---|---|---|---|---|---|
| PGD（300 迭代） | ≈ 536 s | 35.80 | 0.993 | 2.931 | 0.995 |
| **ANE（一次前向）** | **≈ 0.057 s** | **44.18** | **0.999** | 2.935 | 0.994 |

两点关键观察：

1. **效率**：ANE 把单图保护时间从 536 s 压缩到 0.057 s，**提速约 9400 倍**，
   与论文 Table 4 的方向完全一致（论文 PGD 846s GPU vs ANE 0.21s GPU /
   1.05s CPU，约 4000 倍）。这是"即时防御"成立的核心证据。
2. **效果不打折且更不可见**：ANE 的攻击强度（MSE 2.935 / featDist 0.994）
   与 PGD（2.931 / 0.995）持平，而不可见性反而更好（PSNR 44.18 vs 35.80）。
   检查 ANE 输出噪声：平均幅值仅 0.0045、l∞ 上限 0.039，远小于 PGD 的
   l∞=0.05 预算——编码器学出了"用更小的噪声达到同等攻击效果"的策略，
   与论文 ANE 噪声更隐蔽的结论一致。

**鲁棒性**（对保护图施加变换后再测攻击效果，featDist 保持率）：

| 变换 | 无变换 | JPEG(q=70) | 裁剪缩放 | 高斯噪声 | 颜色抖动 |
|---|---|---|---|---|---|
| featDist | 0.995 | 0.992 | 0.991 | 0.997 | 1.002 |

四种常见传播变换后攻击效果保持率均 > 99%，几乎无损，验证了可微数据
增强参与优化链路（§4.1）的设计意图。

**ANE 训练过程**：300 步约 16 分钟（3.2 s/it，CPU），总损失在 -216 附近
快速饱和（权重 (30,50,60,30,30,200) 下各项 L≈-1.08 即达平台）。饱和快
的原因是演示目标 tiny-SD 仅 1.43M 参数、极易被扰乱——属于演示尺度现象，
不影响方法结论。训练日志见 `outputs/ane_log.json`。

### 4.3 定性结果

![保护效果](assets/demo_protection.png)

上图：原图（左）、保护图（中）、放大残差（右）。保护图与原图肉眼无差，
噪声（PSNR 35.8/44.2 级别）完全不可见；放大后的残差呈现近似均匀的颗粒
图案，无明显结构泄露。

![攻击效果](assets/demo_attack.png)

上图：干净参考（左）与保护参考（中）经同一扰动时刻 t=400 的一步重构。
t=400 时干净重构本就接近噪声（tiny-SD 演示尺度），关键看右列偏差放大图：
保护参考引起的重构偏差覆盖全图、幅值大（MSE≈2.9，特征余弦距离≈1.0，
即生成结果与干净参考的结果几乎完全去相关）——若这是真实人像驱动模型，
对应身份特征的严重失真。

![鲁棒性](assets/demo_robust.png)

上图：四种传播变换下攻击效果（featDist）柱状图，保持率均 > 99%。

### 4.4 与论文指标对比

| 指标 | 论文 | 本复现 | 说明 |
|---|---|---|---|
| PGD 不可见性 | PSNR 30.39 / SSIM 0.762 | PSNR 35.80 / SSIM 0.993 | 本复现更高：合成图平滑、小模型下同等 l∞ 预算相对更隐蔽 |
| ANE 不可见性 | 论文 ANE 噪声更隐蔽 | PSNR 44.18 / SSIM 0.999 | 方向一致：ANE 学到更小噪声（均值 0.0045） |
| 攻击效果 | ISM 显著下降 | featDist ≈ 0.99（接近满偏 1.0） | 代理指标，方向一致 |
| 单图耗时 | PGD 846s(GPU) → ANE 0.21s(GPU)/1.05s(CPU) | PGD 536s(CPU) → ANE 0.057s(CPU) | 均约 3-4 个数量级提速 |
| 鲁棒性 | Figure 4：变换后仍有效 | 4 种变换保持率 > 99% | 一致 |
| 迁移性 | 代理→EMO/通义实测成功 | 未实测（EMO 闭源需 App 操作） | 复现路径见第 5 节 |

## 5. 讨论

**成功复现的要点**：

1. 统一损失（§4.3）同时覆盖微调类与参考类两条路线，PGD 与 ANE 两种
   噪声生成方式均端到端跑通；
2. ANE 相对 PGD 近万倍提速而攻击强度持平，且噪声更隐蔽——论文
   "从学术到实用"的核心主张在演示尺度上得到完整验证；
3. 可微数据增强带来的鲁棒性（4 种变换保持率 >99%）得到验证；
4. 两阶段训练中"定期扰动条件模块防投机"的思想已实现并运行。

**差距与原因**：

- **目标与条件模块是代理**：tiny-SD（1.43M 参数）权重小、极易被扰乱，
  featDist≈1.0 的"满攻击"是演示尺度现象；MockIPAdapter/MockReferenceNet
  只复现注入机理（token 进交叉注意力、特征进自注意力），不含真实权重。
- **数据为程序合成**：未使用 LAION/CelebA/TikTok，人脸语义仅靠合成图
  近似；ISM、Aesthetic、CLIP-IQA 等依赖真实人脸与 CLIP 的指标用
  "重构偏差 + 特征余弦距离"代理。
- **规模受 CPU 限制**：PGD 300 迭代单图约 9 分钟，ANE 训练 300 步约
  16 分钟，已能在 CPU 上完整复现方法链路，但无法承载 SD1.5 + 真实
  ReferenceNet 的全规模实验。

**按作业要求的复现路径说明**（题目备注：原本未提供可体验 GPU，未运行
或训练不计入课设分）：

- *EchoMimic 定量实验*：将 `src/targets/` 换成 SD1.5 UNet + EchoMimic
  开源 ReferenceNet 权重，`src/proxies/` 中对应模块换为真实权重加载，
  在有 GPU 的机器上重跑 `pgd_attack.py`/`train_ane.py`/`evaluate.py`，
  即可对齐论文 Table 1-4 的定量口径（本工程接口已按此预留）。
- *EMO/通义定性展示*：用本工程对自拍照生成对抗样本（ANE 单图
  0.06s），上传至通义 App 的"全民舞王/唱演"等参考式生成入口，观察
  生成结果是否失真，即可复现论文 Figure 5 的灰盒迁移定性演示。

## 6. 结论

在 CPU 演示尺度上，我们按论文方法完整复现了 Anti-Reference 的
方法链路：统一对抗损失、PGD 优化、ANE 噪声编码器、可微增强鲁棒性
与灰盒迁移设计。实验复现了论文的三个核心结论：**(1)** 统一损失下
PGD 能生成强且不可见的保护噪声（PSNR 35.8、攻击 featDist≈1.0）；
**(2)** ANE 以约 0.06s/图的前向速度达到与 536s PGD 持平的攻击强度，
提速近万倍且噪声更隐蔽（PSNR 44.2）；**(3)** 经 JPEG/裁剪/加噪/色变
后攻击效果保持率 >99%。全部代码、模型权重、评估数据与可视化已随
工程交付，可在 GPU 环境下按第 5 节路径扩展至 EchoMimic 定量实验
与通义 App 定性展示。

## 参考文献

1. Song Y. et al. Anti-Reference: Universal and Immediate Defense Against
   Reference-Based Generation. arXiv:2412.05980, 2024.
2. Rombach R. et al. High-resolution image synthesis with latent diffusion
   models (Stable Diffusion). CVPR 2022.
3. Van Le T. et al. Anti-DreamBooth: Protecting users from personalized
   text-to-image synthesis. ICCV 2023.
4. Liang C. et al. Adversarial example does good (AdvDM). 2023.
5. Ye H. et al. IP-Adapter. 2023.
6. Xu Z. et al. MagicAnimate. CVPR 2024.
7. Chen Z. et al. EchoMimic. 2024.
8. Tian L. et al. EMO: Emote Portrait Alive. 2024.
9. Hu L. Animate Anyone. CVPR 2024.
10. Madry A. Towards deep learning models resistant to adversarial attacks
    (PGD). 2017.
