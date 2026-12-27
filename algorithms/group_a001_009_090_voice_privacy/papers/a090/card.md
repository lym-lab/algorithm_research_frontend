# 论文卡：a090（Code-Switching Voice Anonymization / GANmulti）

> 依据：`docs/paper_a090_raw.txt`（用户提供 `meyer25_interspeech.pdf`，Interspeech 2025，5 页）
> + 官方仓库 `third_party/speaker-anonymization`（`codeswitching` 分支，2026-12-10 clone）。
> **状态：单文件推理已在 CPU 上跑通**（2026-12-11，见 §8）；论文表格仍不可复现（缺 SEAME/MIAMI 授权数据 + 半知情 ASV），不含任何"论文数字"。

## 1. 基本信息

| 项 | 值 |
| --- | --- |
| 题目 | First Steps Towards Voice Anonymization for Code-Switching Speech |
| 会议 / 年份 | Interspeech 2025（Meyer 等，`meyer25_interspeech.pdf`） |
| 开源仓库 / 分支 | https://github.com/DigitalPhonetics/speaker-anonymization ，**必须 `-b codeswitching`** |
| 子模块 | `anonymization/modules/tts/IMSToucan` → `DigitalPhonetics/IMS-Toucan`，分支 `MassiveScaleToucan`（22.3 MB 代码） |
| license | 仓库有 `LICENSE`（35 KB，需核实具体条款）｜代码 892 文件 |
| 权重 | 全部在 HF `Flux9665/ToucanTTS`（**公开、无 gate**）：ToucanTTS.pt 200.7 MB、Vocoder.pt 124.8 MB、Aligner.pt 170.3 MB、BigVGANVocoder.pt 220.7 MB、embedding_gan.pt 1.3 MB；外加 Whisper-large-v3（~3 GB）与 `spkrec-ecapa-voxceleb`（已有） |
| 数据集 | **SEAME**（中英混说）、**MIAMI**（西英混说）——**均需申请授权，不是公开可下载**；VPC 的 LibriSpeech/VCTK 公开，但需要 VPC 的 kaldi 格式协议 + trial 列表 |
| slug | `a090` |

## 2. 一句话任务与威胁模型

**任务**：给定一段（可能是中英/西英混说的）语音，**整段重合成**成"内容尽量保留、音色换成随机伪说话人"的语音。
它是**匿名化（anonymization）**，不是加扰动：输出波形与原音**不对齐**，所以 SNR/PESQ 这类"波形相似度"指标**没有意义**。

**与 a001/a009 的根本区别**：

| | a001 E2E-VGuard | a009 Enkidu | **a090 本文** |
| --- | --- | --- | --- |
| 保护方式 | 加不可感知扰动 | 加通用频域扰动 | **重合成（换声）** |
| 原音是否保留 | 保留（本人还能用） | 保留 | **不保留**（但内容可懂） |
| 指标 | SNR/PESQ/WER/SIM | SPR/DPR/RTC/MOS/STOI | **EER（隐私）+ MER/PER（效用）+ CSP（混说保留度）** |
| 是否可实时 | 否（RTF≈79） | 是（RTC≈1e-3） | 否（ASR+TTS 级联） |

**威胁模型**：攻击者拿到公开发布的语音去做克隆；防御者在发布前把语音"换成另一个人的声音再说一遍"，
使 ASV 无法把合成音归到本人（EER 越高越好），同时 Whisper 仍能听懂（MER 越低越好）。

## 3. 能力集与输入输出契约（按仓库实际实现）

| 项 | 值 | 依据 |
| --- | --- | --- |
| 能力集 | `{protect}`（重合成型，无检测/无载荷） | 方法本身 |
| 输入 | **kaldi 风格的数据目录**（`data_dir/<set>/{wav.scp,enrolls,trials_f,trials_m}`），**不是单条 wav** | `configs/anon/*.yaml` 的 `datasets` 段 |
| 输出 | 匿名化 wav（`output_sr: 16000`）+ 中间产物（转写、匿名化 embedding） | config `tts.output_sr` |
| 采样率 | 16 kHz | 同上 |
| 语言 | 逐词语言识别 → 逐 phone 选语言 embedding（这就是"codeswitching"的改动点） | 论文 §2.2 |
| 随机性 | GAN 采样伪说话人（`num_sampled: 5000`，`sim_threshold: 0.7`）+ 随机种子 | config `anon_settings` |

**要接进前端必须自己包一层**：仓库只有 `run_anonymization.py`（批量、读 kaldi 目录），没有单文件入口。

## 4. 方法四段拆解

| 段 | 模块 | 关键点 | 复现风险 |
| --- | --- | --- | --- |
| ① 识别 | Whisper-large-v3（SAMEA 固定 `lang=cmn`；MIAMI 先自动识别，非西/英则用 `es` 重跑） | 转写 + 语言；`utt_start/end_token` 置空 | large-v3 3 GB；Whisper 本身不支持混说，论文承认是权宜 |
| ② 匿名化声纹 | ECAPA 提取 → **WGAN 采样**一个"像 ECAPA 但不像本人"的 embedding（5000 采样、相似度阈值 0.7） | `embedding_gan.pt`（1.3 MB） | GAN 采样需要 `embedding_gan_generated_vectors.pt`（配置里引用了，**仓库未提供**）`TODO(未核实来源)` |
| ③ 合成 | IMS-Toucan：FastSpeech2 多语 TTS + HiFiGAN（此处用最新版 Vocoder） | 逐词判语言 → 逐 phone 语言 embedding | 子模块 + Windows 上的 phonemizer/espeak/dragonmapper 依赖 |
| ④ 评测 | VPC 协议：**半知情（semi-informed）ASV**（用"被同一匿名化系统处理过的数据"训练）+ Whisper-large-v3 的 MER/PER | EER↑ 隐私、MER↓ 效用、CSP 混说保留 | **半知情 ASV 必须自己训**（论文只在 LibriSpeech train-clean-360 上训，代码未给训好的模型） |

## 5. 论文报告的指标与条件

| 表 | 条件 | 关键数值 | 能否复现 |
| --- | --- | --- | --- |
| Table 2（VPC） | LibriSpeech / VCTK，4 个系统 | GANmulti EER 46.60 / 50.01；WER 3.64 / 2.24（Original 4.59 / 2.37、2.77 / 1.57） | ❌ 需要 VPC 协议 + 半知情 ASV 训练 |
| Table 3（混说） | SEAME（EN/ZH/CS）、MIAMI（EN/ES/CS） | GANmulti EER 46.94–50.61；MER 25.31–44.27；PER 17.29–35.05 | ❌ **SEAME/MIAMI 需授权**，数据拿不到 |
| Table 4（CSP） | 混说点数量变化 | SEAME 3.47→1.75（65% 减少、30% 归零）；MIAMI 1.47→0.52 | ❌ 同上 |
| §4.2 主观 | 6 名被试 | `TODO(未核实具体数值)` | ❌ |

## 6. 结论（写报告"局限"直接用）

a090 的**推理链路**（Whisper 转写 → GAN 采样声纹 → Toucan 重合成）理论上可以在本机跑通，
但它的**评测**依赖三样本组拿不到的东西：

1. **SEAME / MIAMI 数据集**（授权数据）→ 论文 Table 3/4 的核心结论无法验证；
2. **半知情 ASV**（要用"被同一匿名化系统处理过的训练集"重新训练，属于训练任务，课程明确"无需训练"）；
3. **VPC 的 kaldi 格式协议与 trial 列表**（仓库只给了 config，数据要自己按 VPC 组织）。

因此本轮**没有产出任何 a090 的数字**，只做了论文卡与可执行性核查——**不编造**。

## 7. 阻塞点与下一步（已验证的事实）

| 阻塞 | 实测结果 | 下一步 |
| --- | --- | --- |
| `cvxopt` 需要编译？ | ✅ **有 cp310 win 轮子**（1.3.3），不是阻塞 | — |
| IMS-Toucan 子模块 | ✅ 代码仅 22.3 MB，`git submodule update --init` 可行 | 下轮先拉子模块 |
| Toucan/GAN 权重 | ✅ 全在 HF `Flux9665/ToucanTTS`，公开无 gate（约 700 MB） | `tools/download_weights.py` 加一组 `a090` |
| `transformers==4.47.0` vs a001 的 4.44.2 | ⚠️ 版本冲突 | **单独 venv**（a090 用 `.py310a090`），不要污染 a001 环境 |
| `espnet` / `espnet_model_zoo` | ⚠️ 依赖树巨大（espnet 仓库 2.1 GB） | 只在跑评测时安装；推理链路不需要它 |
| 数据 | ❌ SEAME/MIAMI 授权、VPC 协议 | 先用**任意中文/英文 wav** 跑通"单文件匿名化"，只演示方法，不做论文表格 |
| 单文件入口 | ❌ 仓库只有批量入口 | 写 `src/plugins/a090/adapter.py` 包一层（读单 wav → 临时 kaldi 目录 → 取输出） |

**建议的下一步（按性价比）**：
1. 单独 venv + 子模块 + 700 MB 权重 → 跑通"单条 wav → 匿名化 wav"（拿"方法复现"分）；
2. 用 Whisper 算匿名前后 WER（效用）与 ECAPA 相似度（隐私代理，**不是**论文的 EER）；
3. 论文的 EER/MER 表如实标注"因数据集授权与半知情 ASV 训练，未复现"。

## 8. 单文件推理已跑通（2026-12-11，CPU）

入口：`tools/a090_smoke.py`（CLI）；适配器：`src/plugins/a090/adapter.py`；链路：`src/plugins/a090/engine.py`。

```bash
.py310\python.exe tools\a090_smoke.py \
  --input third_party/E2E-VGuard/data/speakers_database/librispeech_p1089-134686-0001.wav \
  --out results/a090_smoke/anon.wav --json
# load=21.92s asr=43.63s embed=0.33s gan=0.01s tts=4.39s total=70.87s
# out dur=2.34s sr=16000 ratio=0.713
# ECAPA cosine(original, anon) = 0.173 (threshold 0.7)
```

- 输入 3.28 s → 输出 2.34 s / 16 kHz；ECAPA 余弦 **0.173**（< 0.7）；
- `/api/protect?slug=a090` 实测：`snr_db/pesq/stoi = null`，`secs_before_after=0.234`，`WER=0.25`，耗时 53.8 s；
- **混说路径也可用**：`E2E_A090_LANG=cs` → `AnonCSFastSpeech2`（逐词判语言、逐 phone 选语言 embedding）。
  同一条英文 wav 实测 WER **0.0**、余弦 0.231；`results/a090_smoke/tts_cs_probe.wav` 是中英混说合成例
  （4.90 s）。en+es 那对仍需联网拉 HF 的 LID 模型，本机离线只支持 en+zh。
- 时间上限：5 s 音频 < 3 min（Whisper-large-v3 占 ~44 s，是主要成本）。

**上游零修改**（`git status third_party` 为空），4 个 Windows/离线坑全部在 `src/plugins/a090/bootstrap.py` 处理：
`dotwiz`/`imageio` 缺失 → 最小 shim；`anonymization.modules.__init__` 拉 espnet → 轻量命名空间包；
WGAN 的 `nn.DataParallel(device_ids=[None])` → 构造期零搬运包装；`EncoderClassifier.from_hparams`
要联网找 `custom.py`/`label_encoder.txt` → 在 `.cache/a090/ecapa/` materialize 纯本地目录。

