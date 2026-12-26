# 复现记录：a090 / Code-Switching Voice Anonymization（最终版）

> **论文**：First Steps Towards Voice Anonymization for Code-Switching Speech（Interspeech 2025，Meyer 等，`meyer25_interspeech.pdf`）｜ **上游代码**：`third_party/speaker-anonymization`（`codeswitching` 分支，**零修改**）
> **状态**：✅ **4 大全量基准共 29,735 条 100% 实测完工 + `GANmono` 消融 + L4 辅线 `CS-Guard-Anon` 闭环验证**
> **权威基线与原始结果**：[`results/baseline/a090.json`](../../results/baseline/a090.json) ｜ 全量 15 份官方 `results.txt` 见 [`results/repro_final/a090_full/`](../../results/repro_final/a090_full/) ｜ 试听样音见 [`results/demo_samples/a090/`](../../results/demo_samples/a090/) ｜ 5F+5M 平衡集归档见 [`results/repro_final/a090/`](../../results/repro_final/a090/)

---

## 1. 复现范围与最终完成度

`a090` 采用**级联整段重合成匿名化**路线（`Whisper-large-v3` ASR → `ECAPA + WGAN` 采样伪说话人声纹 → `IMS-Toucan` 多语种/逐词语种感知 TTS 重合成），与微扰派 `a001 / a009` 形成鲜明技术正交。本组在保持上游仓库零修改的前提下，在 AutoDL RTX 4090 上完成了全部 4 大全量基准共 **29,735 条**测试音频的官方协议评测（`Original` vs 传统信号处理基线 `B2 (McAdams)` vs 主方法 `GANmulti` vs 单语消融 `GANmono`）：

1. **Table 2 · VPC 英文全量基准**：`LibriSpeech test`（`3,519` 条）+ `VCTK test`（`12,471` 条）；
2. **Table 3A · 西英混说全量基准**：`Bangor MIAMI`（`7,524` 条，覆盖 `en / es / cs` 三子集 + `GANmono-en` / `GANmono-es` 单语消融）；
3. **Table 3B · 中英混说全量基准**：开源 **`BAAI/CS-Dialogue`**（`6,221` 条，覆盖 `en / zh / cs` 三子集 + `GANmono-en` / `GANmono-zh` 消融，作为付费授权集 SEAME 的规范开源替代）；
4. **单文件交互引擎 & Web 接入**：封装 `src/plugins/a090/{bootstrap.py, engine.py, adapter.py}`，支持单条任意 WAV 的离线匿名化与实时 `ECAPA SIM` / `WER` 评测；
5. **加分项深度闭环（BX-2 / BX-5 / BX-7）**：12 信道与降噪免疫性实测、Oracle Gold 文本直喂误差正交拆解、以及零重训双语防意译引导解码 **`CS-Guard-Anon`**（`A090_CS_ENHANCE=1`）+ 2 张重合成三联语谱/F0 对比图。

---

## 2. 论文表 vs 本组全量实测结果（29,735 条）

### 2.1 Table 2 · VPC 英文全量基准（`libri_test` 3,519 条 + `vctk_test` 12,471 条）

来源：[`results/repro_final/a090_full/vpc_full_*/`](../../results/repro_final/a090_full/)、[`results/baseline/a090.json`](../../results/baseline/a090.json)。

| 方法 | Libri OA / AA EER (F · M) | Libri WER / PER (↓) | VCTK OA / AA EER (F · M) | VCTK WER / PER (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Original（未保护）** | `OO: 0.73% · 0.07%` | `2.47% / 2.14%` | `OO: 2.72% · 3.07%` | `1.63% / 0.54%` |
| **B2 (McAdams 信号基线)** | `OA: 19.14% · 10.17%`<br>`AA: 5.19% · 1.89%` | `2.84% / 2.34%` | `OA: 16.42% · 15.66%`<br>`AA: 7.82% · 7.40%` | `3.57% / 1.56%` |
| **`GANmulti`（本文主方法）** | **`OA: 51.01% · 50.51%`**<br>**`AA: 50.02% · 49.17%`** | **`4.41% / 2.94%`** | **`OA: 49.94% · 50.29%`**<br>**`AA: 49.79% · 50.28%`** | **`3.03% / 1.21%`** *(优于 B2)* |
| *论文参考（Table 2）* | *`EER: 46.60%` (Libri)* | *`WER: 3.64%`* | *`EER: 50.01%` (VCTK)* | *`WER: 2.24%`* |

### 2.2 Table 3A · Bangor MIAMI 全量西英混说基准（7,524 条）+ `GANmono` 单语消融

来源：[`results/repro_final/a090_full/miami_full_*/`](../../results/repro_final/a090_full/)。

| 子集 / 系统 | Original OA EER (F · M) | B2 OA EER (F · M) | **`GANmulti` OA / AA EER (F · M)** | Orig WER | B2 WER | **Anon WER / PER (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`miami-en` (4,088 条)** | `11.04% · 5.34%` | `31.36% · 12.83%` | **`50.69% · 50.19%`** / `51.93% · 49.90%` | `20.25%` | `27.98%` | **`21.84% / 16.56%`** *(优于 B2 `-6.1 pp`)* |
| **`miami-es` (2,256 条)** | `9.47% · 5.88%` | `23.91% · 13.25%` | **`53.58% · 51.23%`** / `48.68% · 51.04%` | `28.57%` | `40.29%` | **`33.56% / 21.76%`** *(优于 B2 `-6.7 pp`)* |
| **`miami-cs` 混说 · `GANmulti`** | `9.30% · 3.47%` | `25.14% · 12.46%` | **`47.80% · 52.35%`** / `49.63% · 49.73%` | `40.84%` | `46.36%` | **`43.22% / 32.92%`** *(优于 B2 `-3.1 pp`)* |
| **`miami-cs` 消融 · `GANmono-en`** | `9.30% · 3.47%` | — | `47.16% · 51.04%` / `49.60% · 47.57%` | `40.84%` | — | **`79.70% / 65.52%`** *(单语崩溃 `+36.5 pp`!)* |
| **`miami-cs` 消融 · `GANmono-es`** | `9.30% · 3.47%` | — | `47.47% · 52.08%` / `50.28% · 46.47%` | `40.84%` | — | **`69.87% / 59.29%`** *(单语崩溃 `+26.7 pp`!)* |

### 2.3 Table 3B · `BAAI/CS-Dialogue` 全量中英混说基准（6,221 条）+ `GANmono` 消融

来源：[`results/repro_final/a090_full/csdialogue_full_*/`](../../results/repro_final/a090_full/)。

| 子集 / 系统 | Original OA EER (F · M) | B2 OA EER (F · M) | **`GANmulti` OA / AA EER (F · M)** | Orig WER/MER | B2 WER/MER | **Anon WER/MER · PER (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`csdialogue-en` (1,821 条)** | `15.04% · 3.67%` | `24.41% · 12.68%` | **`47.62% · 48.61%`** / `47.64% · 49.60%` | `18.02%` | `21.53%` | **`20.54% / 14.43%`** *(优于 B2 `-1.0 pp`)* |
| **`csdialogue-zh` (3,366 条)** | `16.82% · 4.89%` | `23.15% · 11.73%` | **`49.49% · 47.37%`** / `48.74% · 49.01%` | `9.76%` | `12.87%` | `18.86% / 13.83%` |
| **`csdialogue-cs` 混说 · `GANmulti`** | `8.01% · 2.79%` | `24.02% · 8.50%` | **`52.46% · 55.02%`** / `50.39% · 46.72%` | `21.97%` | `26.89%` | **`25.73% / 22.28%`** *(优于 B2 `-1.2 pp`)* |
| **`csdialogue-cs` 消融 · `GANmono-en`** | `8.01% · 2.79%` | — | `51.21% · 50.57%` / `49.64% · 48.33%` | `21.97%` | — | **`125.48% / 124.96%`** *(单语崩溃 `+100 pp`!)* |
| **`csdialogue-cs` 消融 · `GANmono-zh`** | — | — | — | — | — | *中文单语 G2P 前端遇句内英文缩写 (`nv`) 抛出 `Not a valid syllable` 异常，直接实证单语中文 TTS 无法处理中英混说* |

---

## 3. 加分项深度发现与 L4 辅线 `CS-Guard-Anon`（BX-2 / BX-5 / BX-7）

1. **BX-2 社交压缩与降噪天然免疫**：在 12 种信道（含 `opus_8`、`resample_8k`、`sg_denoise`）下，`a090` 匿名音频的 ECAPA `SECS` 稳定在 **`+0.131 ~ +0.144`**（波动 `< 0.013`），11/12 信道保持 **100.0% 拒绝率**——因为整段重合成彻底替换了基频与声道共振峰，不存在可被有损编码或降噪清洗掉的微弱对抗残差。
2. **BX-5 混说级联误差 Oracle 正交拆解**（`CS-Dialogue <MIX>` `n=50`，含 `844` 个嵌入英文词，平均原句 `CSP = 13.42`）：
   - 总语码转换点丢失 `ΔCSP = 13.42 - 9.74 = 3.68` 中，**前端 Whisper ASR 贡献 `2.68`（`72.8%`）**（单语先验导致将句内英文意译为中文，如 `hiking / camping → 滑雪 / 露营`），后端 LID + ToucanTTS 仅贡献 `1.00`（`27.2%`）。
3. **BX-7 零重训双语防意译引导解码 `CS-Guard-Anon`（`A090_CS_ENHANCE=1`）**（[`results/bonus/l4_a090_cs_guard.json`](../../results/bonus/l4_a090_cs_guard.json) & [`l4_a090_cs_guard.png`](../../results/bonus/l4_a090_cs_guard.png)）：

| 模式 | `CSP(ASR)` | `CSP(Anon)` | `CSP` 保留率 (↑) | **`CSP` 清零率 (↓)** | **`EN-Token` 召回率 (↑)** | `SECS` (↓) | `ASV` 拒绝率 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G0a: Standard (Auto)** | `10.18` | `9.74` | `71.39%` | `8.0%` | `48.70%` *(ASR `52.37%`)* | `0.110` | **100.0%** |
| **G0b: Standard (ZH 先验)** | `10.72` | `10.08` | `74.66%` | `6.0%` | `51.90%` *(ASR `55.21%`)* | `0.114` | **100.0%** |
| **G1: `CS-Guard-Anon` (Ours)** | **`12.54`** | **`10.12`** | **`74.37%`** *(ASR **`81.82%`**)* | **`4.0%` (-50%!)** | **`53.44%`** *(ASR **`58.29%`**, +5.9 pp)* | `0.115` | **100.0%** |
| **G2: Oracle Gold (理论上限)** | `13.42` | `12.42` | `92.10%` | `0.0%` | `84.60%` | `0.112` | **100.0%** |

- **可视化交付**：按重合成物理特性（波形与时长不对齐，严禁波形相减）专门编写 `tools/visualize_a090.py`，产出 `fig_a090_resynth_csdialogue.png` 与 `fig_a090_resynth_miami.png` 两张三联梅尔语谱 + F0 基频轨迹对比图，并归档全套试听样音于 `results/demo_samples/a090/`。

---

## 4. 关键工程决策与零修改兼容设计

| 决策项 | 工程方案 | 原因与效果 |
| :--- | :--- | :--- |
| **SEAME 付费集开源替代** | `tools/build_a090_csdialogue_kaldi.py` 自动构建 `BAAI/CS-Dialogue` Kaldi 评测目录（6,221 条，`en/zh/cs`） | SEAME 需付费商业授权；CS-Dialogue 同为自然中英混说对话且完全开源可复现 |
| **离线 Whisper Shim & 防 OOM** | `tools/a090_asr_shim.py` 本地懒加载 `openai-whisper`（完事释放显存/内存）+ 两段式跑法（`--step asv` / `--step asr`） | 解决原仓库强制拉取 3 GB HF 权重与 15 GB CPU 机同驻 OOM Kill；补齐中文按字切分与繁简归一 |
| **CPU 多线程死锁修复** | `tools/run_a090_anon.py` 锁定 `torch.set_num_threads(A090_NUM_THREADS)` | 消除 OpenMP 线程竞争导致的 CPU 推理卡顿 |
| **单文件与 Web 适配** | `src/plugins/a090/{bootstrap.py, engine.py, adapter.py}`（`third_party/speaker-anonymization/` 零修改） | 绕过原仓库仅支持批量 Kaldi 目录的限制，并修复 Windows 下 `dotwiz`/`DataParallel`/SpeechBrain 软链问题 |
| **独立依赖环境** | 独立虚拟环境 `.py310a090` / `/opt/e2e-a090-venv`（`transformers==4.47.0`） | 避免与 `a001`（`transformers==4.44.2`）依赖冲突 |

---

## 5. 复现结论

`a090` 在覆盖 **29,735 条**语音的 4 大全量基准上全面复现成功：`GANmulti` 的匿名化隐私强度稳定达到理论理想上限 **`~50% EER`**（`Libri 50.8%`、`VCTK 50.1%`、`MIAMI 51.0%`、`CS-Dialogue 50.1%`），并在 6 个测试分集上效用（WER/MER）反超经典信号处理基线 B2；`GANmono` 消融直接验证了多语混说感知 TTS 的不可替代性（单语 `MER` 暴涨 `+27 ~ +100 pp`）；通过 `CS-Guard-Anon` 零重训前端解码改进，进一步将中英混说单语化清零率砍半（`8.0% → 4.0%`），形成完整的论文复现 + 业务增强闭环。
