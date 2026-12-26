# 精读笔记：a001 / E2E-VGuard

> 逐节对照 `docs/paper_raw.txt`，把论文的公式、超参、表格与官方代码的行号对齐。
> 凡是"论文说了、代码没写"或"代码写了、论文没说"的地方都单独标出，这些是复现时最容易踩的坑。

## 1. 问题设定（§3.1–3.2）

- 现实链路：`音频 x → ASR 转写 → (文本, 音频) 对 → 微调 / 零样本 TTS`。
- 攻击者看不到文本标注，因此 ASR 的输出直接决定 TTS 学到的音素对齐；**只要 ASR 转错，TTS 的"文本-发音"对齐就被破坏**。
- 目标函数（Eq.1）：`L(x′) = L_asr(x′) + α·L_fea(x′) + β·L_psy(x′)`，约束 `||x′−x||_p ≤ ε`、`x′ ∈ [−1,1]^T`。
- 论文用 ℓ∞ 约束（`ε = 8/255`），代码用 `clamp(δ, −ε, ε)` 实现（`E2E_VGuard.py:551`）。

## 2. 音色保护（§3.3）

- **编码器集成**：6 个编码器 + 1 个 MFCC 提取器（Table 标注"Encoder Ensemble with Feature Extractor"）。
  | # | 编码器 | 代码位置 | 输出形状 | 作用 |
  |---|---|---|---|---|
  | 1 | VITS posterior encoder `enc_q` + `flow` | `E2E_VGuard.py:194-207` | [1,192,L] | VAE 类 TTS 的隐空间 |
  | 2 | GPT-SoVITS posterior encoder（32 kHz） | `:210-222` | [1,192,L] | GPT 类 TTS 的隐空间 |
  | 3 | MFCC(40) | `:162`, `:233` | [1,40,T] | 传统声学特征，覆盖 LLM 的离散 token 前端 |
  | 4 | WavLM-base-plus 最后一层隐状态 | `:236-237` | [1,768,T] | 自监督声纹表征 |
  | 5 | CosyVoice CAM++（ONNX→torch） | `:171-173`, `:240-246` | [1,192] | 说话人验证模型 |
  | 6 | StyleTTS2 style encoder（24 kHz mel） | `:179-182`, `:249-261` | [1,128] | 风格/音色 |
- **Untargeted**（Eq.2）：`L_fea = Σ_i CS(E_i(x), E_i(x′)) + CS(M(x), M(x′))`，即最小化余弦相似度。
- **Targeted**（Eq.3）：先按特征距离从 `data/speakers_database` 里挑"最不像"的说话人 x_t，再 `L_fea = −Σ[...]`（推向它）。
- 代码里 CosyVoice 那一路乘了 0.5（`E2E_VGuard.py:270-283`），论文没写——**这是代码独有细节，必须按代码**。
- 论文 α=500（`§4.1`），代码对 wav2vec2 目标就是 `weight_feature = 500`（`:505`）。

## 3. 发音保护（§3.4）

- 对 ASR 做**定向**对抗：把 x′ 推向目标文本 y_t，而不是让它变成乱码（避免攻击者起疑）。
- 目标文本策略：
  - untargeted 音色模式：从论文给定的 461 词长文本 `long_script`（`E2E_VGuard.py:61`）里**随机截取与 ASR(x) 等长**的一段；
  - targeted 音色模式：用被选中说话人的转写文本。
- `L_asr`：wav2vec2 用 CTC loss（`torch.nn.CTCLoss(blank=0)`，`:64`），Whisper 用交叉熵（`:316-348`），NeMo 模型用 alignment 上的 CTC（`:350-361`）。
- **注意**：`_transcribe` 对 wav2vec2 会把结果 `.lower()`（`:134`），而目标文本在 `compute_asr_loss` 里被 `.upper()`（`:306`）——大小写处理不对称，是代码原样。

## 4. 心理声学（§3.5）

- 频域掩蔽：`L_psy = (1/F)·Σ_f max(0, p_{x′−x}(f) − θ_x(f))`（Eq.5），θ_x 为原音频的掩蔽阈值。
- 实现：`masker.py` 的 `Masker._compute_masking_threshold` / `batch_forward_2nd_stage`，移植自 V-Cloak 的 MATLAB 听觉模型（含 ATH、Bark 带、扩展与掩蔽衰减）。
- 另加 `L2 = ||x′−x||_2`（Eq.6），代码权重 0.1（`:507`）。
- β=5e-3（论文 §4.1 与代码一致）。

## 5. 优化（Algorithm 1 + 代码）

| 项 | 论文 | 代码 | 备注 |
|---|---|---|---|
| 初始 δ | `init_perturbation(−ε,ε)` | `torch.randn` 缩放到 max=ε（`:421-423`） | 无种子 |
| 更新 | `δ ← Clamp(−sign(∇L), −ε, ε)` | `delta = lr·sign(grad)·(−1)`（`:549`） | **步长是 lr 而非 1** |
| 学习率 | 未提 | SGD lr=1e-3, wd=0.95；连续 5 步 loss 上升则 lr/=2（`:536-542`） | 代码独有 |
| 投影 | `x′ = Clamp(x+δ,−1,1)` | 同（`:551-553`） | |
| 迭代数 | 500 | 500 | |

**结论**：论文 Algorithm 1 写的是标准 FGSM/PGD 符号步（步长 1），代码是"符号方向 × 学习率"的小步长 PGD。两者数值行为差别很大（代码的 500 步总位移约 500×lr，实际受 ε 投影约束）。复现以**代码**为准，报告中说明。

## 6. 论文表格（要复现的部分）

- Table 1：LibriTTS，微调 6 个 TTS 后的 WER/SIM + SNR/PESQ。→ 只有 SNR/PESQ 可复现。
- Table 2：7 个零样本 TTS。→ 单列（XTTS）可尝试。
- Table 4：消融。→ 不可感知性列可复现。
- Table 9：换 7 种目标 ASR。→ 只做 wav2vec2。
- 时间开销（§A）：4090 上 UT 97.982 s / T 111.495 s。

## 7. 代码与论文不一致 / 缺失清单

1. **步长**：见 §5。
2. **无随机种子**：`torch.randn`、`random.randint` 裸调用 → 同输入两次结果不同。
3. **硬编码 cuda**：`protect.py:36`、`toolbox.py:64`。
4. **输出采样率**：`protect.py:49` 用 `librosa.load(..., sr=24000)` 拿到的 sr 恒为 24000，而 `adv_wave` 实际是输入原始采样率 → 非 24 kHz 输入会被写成变速变调。
5. **依赖声明不全**：`E2E_VGuard.py` 顶部 `import whisper`、`import nemo.collections.asr`，requirements 里都没有。
6. **数据脚本未开源**：LibriTTS 微调脚本、CMU ARCTIC/THCHS30、商业 API 测试脚本均不在仓库里。
7. **VITS 权重仅 Google Drive**：`download_models.py:11-12` 明确要求手动下载 `pretrained_ljs.pth`。
