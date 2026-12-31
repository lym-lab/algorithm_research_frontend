# group_lcxzhy_f0_anonymization · F0 合成说话人匿名化（裸推理包）

> 在提交仓库里的位置：`algorithms/group_lcxzhy_f0_anonymization/`。方法 ID 与前端配置 `public/methods/group_lcxzhy_f0_anonymization.json` 一致。
>
> 本目录只放代码与 4 条样例；权重不进 Git，需要放到本目录的 `models/` 与 `SA-toolkit/`，清单见 [docs/weights.md](../../docs/weights.md)。
> 目录已完成适配：`f0anon/config.py` 以本目录为根解析 `models/`、`SA-toolkit/`，与下面的用法一致。


从开发机的 `f0_anon_minimal` 拆出的最小推理包：只保留**推理代码 + 4 条样例音频**；权重不进仓库，按 [docs/weights.md](../../docs/weights.md) 放到本目录的 `models/` 与 `SA-toolkit/` 后即可运行。
无训练、无预计算、无 HTTP 服务、无前端、无原始数据集（LibriTTS / LibriSpeech / VCTK 全部剥离）。

论文：U. E. Gaznepoglu, N. Peters, *Deep Learning-based F0 Synthesis for Speaker Anonymization*（arXiv:2306.16860v1）

**当前版本：VPC 2024 B6 基模（全部冻结）+ 自训练 F0 回归器（pre-VQ 256 维版，全集 31,393 条训练）**

指标口径、验证结果与已知限制见仓库根目录 [README.md](../../README.md) 第 8 节。

## 运行

环境：Python 3.10（实测 3.10.4），有 NVIDIA GPU 用 GPU，没有则自动用 CPU；全程离线，不联网。

```bash
cd algorithms/group_lcxzhy_f0_anonymization
pip install -r requirements.txt
python run_demo.py
```

默认跑 `samples/` 下 4 条自带样例，结果写到 `outputs/`：`*_anon.wav`（匿名化语音）和 `*_report.json`（指标）。

```
device: cuda
F0 回归器验证指标（best step）: {'vda': 93.09, 'gpe': 23.81, 'fpe': 19.65, 'mae': 23.2, 'logr': 0.81}
[1] 01_female
    时长 6.98s -> 6.98s | F0 源 171.6 Hz | 回归器预测 212.6 Hz | 输出 207.8 Hz
    清浊音一致率 84.5% | 目标说话人 #66 (2836) / 池 247 人 | 说话人余弦相似度 0.023
[2] 02_female
    时长 7.54s -> 7.54s | F0 源 202.9 Hz | 回归器预测 181.1 Hz | 输出 160.0 Hz
    清浊音一致率 84.6% | 目标说话人 #116 (4195) / 池 247 人 | 说话人余弦相似度 0.133
[3] 03_male
    时长 7.51s -> 7.52s | F0 源 118.8 Hz | 回归器预测 112.0 Hz | 输出 158.4 Hz
    清浊音一致率 80.6% | 目标说话人 #113 (412) / 池 247 人 | 说话人余弦相似度 0.037
[4] 04_male
    时长 8.23s -> 8.24s | F0 源 126.0 Hz | 回归器预测 144.4 Hz | 输出 175.8 Hz
    清浊音一致率 84.8% | 目标说话人 #164 (6019) / 池 247 人 | 说话人余弦相似度 0.018
```

`outputs/` 下会生成上述运行产物（提交仓库不包含该目录）。本机（RTX 5070 Ti）4 条约十几秒；纯 CPU 跑单条 5 s 样例约 20 秒。

### 自带样例（均为 LibriSpeech test-clean 清晰朗读，6.98–8.23 s）

| 文件 | 说话人 | 性别 | 目标说话人 | F0 源→输出 | 清浊一致率 | 说话人 cos | 输出 ASR WER† | SQUIM MOS‡ |
|---|---|---|---|---|---|---|---|---|
| 01_female.wav | 3729（3729-6852-0044） | F | #66 (2836) | 171.6 → 207.8 Hz | 84.5% | 0.023 | 0.0% (0/19) | 4.40 |
| 02_female.wav | 4507（4507-16021-0035） | F | #116 (4195) | 202.9 → 160.0 Hz | 84.6% | 0.133 | 0.0% (0/14) | 4.33 |
| 03_male.wav | 8455（8455-210777-0033） | M | #113 (412) | 118.8 → 158.4 Hz | 80.6% | 0.037 | 3.7% (1/27) | 4.58 |
| 04_male.wav | 672（672-122797-0055） | M | #164 (6019) | 126.0 → 175.8 Hz | 84.8% | 0.018 | 0.0% (0/23) | 4.34 |

† 用 `wav2vec2-base-960h` 的 CTC 头对输出做贪心转写、与 LibriSpeech 参考文本算 WER，仅作可懂度参考（非 VPC 官方 ASR 评测）。4 条源语音 WER 均为 0。
‡ SQUIM_SUBJECTIVE（torchaudio 客观主观 MOS 预测，相对参考语音），对输出打分的均值（参考取 02_female / 03_male）；源语音自身 4.25–4.34。
目标说话人按样例固定在 `samples.json` 的 `target_idx`。03 用 #113 时 WER 1/27；若换同性别目标 #14（1334）可降到 0%（供试听）。

（上一版为 wav2vec2 768 + one-hot 回归器：MOS 4.595/4.323/4.557/4.379、WER 0/0/0/4.3%、cos 0.008/0.136/0.029/0.012。）

### 常用参数

```bash
python run_demo.py --input my1.wav my2.wav    # 跑自己的音频（任意采样率自动重采样到 16k，时长 0.5–180 s）
python run_demo.py --cpu                      # 强制 CPU
python run_demo.py --seed 42                  # 覆盖种子：目标说话人改按 seed 从 247 人池随机选（默认用 samples.json 里各样例锁定的 target_idx）
python run_demo.py --strength 0.7             # F0 替换强度，1.0=完全用回归器预测值
python run_demo.py --out some_dir             # 输出目录
```

## 推理链路

```
源语音 (16 kHz)
 ├─ SA-toolkit B6 ASR-BN 基模 bn_tdnnf_600h_vq_64（冻结）
 │    └─ 取 VQ 量化前 256 维瓶颈（VQLayer 输入，~20 ms/帧）
 │    └─ 最近邻对齐 10 ms → 逐维标准化（训练时的全局均值/标准差）
 ├─ 目标说话人 one-hot（247 人池，与声码器共用同一份身份表示）
 ├─ F0 回归器 FrameF0(256+247 → 256 → 64 → 32 → 16，ELU)         ← 唯一训练模块
 │    └─ 每 10 ms 帧输出 logF0 + 清浊音 logits → 预测 F0 序列
 │    └─ 后处理：去 <30 ms 浊音孤岛 / 补 <=40 ms 清音缝 / 50 ms 中值平滑
 ├─ ECAPA-TDNN 192 维（spkrec-ecapa-voxceleb）：仅用于报告源/匿名说话人余弦相似度
 └─ SA-toolkit HiFi-GAN 声码器 hifigan_bn_tdnnf_600h_vq_48_v1（冻结）
      └─ 输入：预测 F0（10 ms 平均到 20 ms）+ 源语音 ASR-BN（VQ 后 256 维）+ 目标说话人 one-hot → 匿名波形
```

F0 回归器与声码器的 BN 特征来自同一个冻结的 B6 提取器：回归器用 VQ 前 256 维（信息更完整，清浊判断更准），声码器侧保持基模原样用 VQ 后特征。F0 回归器与声码器共用 247 人 one-hot（LibriTTS train-clean-100 的 247 位说话人，顺序取自 SA-toolkit 声码器池），所以预测出的 F0 跟随的是目标说话人的音高特征，而不是源说话人。

输出报告字段：源/预测/输出 F0 中位数、清浊音比例与一致率（YAAPT 度量输出）、目标说话人池下标与名字、源/匿名 ECAPA 余弦相似度。

## 训练（离线阶段，不在本包内）

- 数据：LibriTTS train-clean-100 全部 247 人，每说话人留 8/2/1 条，31,393 训练 / 1,823 验证（闭集）。
- 输入：冻结 B6 `bn_tdnnf_600h_vq_64` 的 **VQ 前 256 维瓶颈**（forward_pre_hook 取 `tdnnfs[-2].tdnn.bottleneck_func` 的输入），对齐 10 ms + 逐维全局标准化 + 该条语音的 247 维说话人 one-hot（共 503 维）。
- 标签：YAAPT（SA-toolkit torch 版）10 ms F0 / 清浊；损失 L1(浊音帧 logF0) + 28.112 × BCE(清浊)。
- 优化：NAdam lr 1e-3，batch 32，12k 步，milestones 60%/85% ×0.2，约 6 分钟（RTX 5070 Ti）。
- 结果（全验证集 1,823 条）：**VDA 93.09% / GPE 23.81% / FPE 19.65% / MAE 23.20 Hz / logr 0.808**（保存的是最佳 step 9000，val400 口径 VDA 93.19 / GPE 23.90）。
- 对照：同协议下 B6 VQ 后 256 维为 85.32/28.50/23.71/25.26/0.780；wav2vec2 768 为 89.68/24.32/20.10；说话人均值基线 58.9/30.27/25.94 Hz。

## 目录结构

```
f0_anon_minimal/
├── run_demo.py                  # 唯一入口：批量推理 + 打印 + 存 wav/json
├── requirements.txt
├── README.md
├── f0anon/
│   ├── config.py                # 相对路径配置（根目录 = 本文件夹）
│   ├── model.py                 # FrameF0 回归器结构（BN 256 + 说话人 one-hot 247）+ predict_f0
│   ├── features.py              # read_wav / ParSelmouth / YAAPT / PreVQBNExtractor / smooth_f0 / ECAPA
│   ├── vocoder.py               # SA-toolkit HiFi-GAN 封装
│   └── pipeline.py              # get_engine + anonymize（核心链路）
├── models/
│   ├── f0_regressor_prevq.pt   0.6 MB   自训练 F0 回归器（pre-VQ 256，YAAPT 标签，best step 9000，含 norm 均值/标准差）
│   └── spkrec-ecapa-voxceleb/    87 MB   仅做说话人余弦相似度
├── SA-toolkit/                  180 MB
│   ├── satools/                 源码包（只用于加载下列两个权重）
│   └── egs/
│       ├── vc/libritts/exp/hifigan_bn_tdnnf_600h_vq_48_v1/final.pt   124 MB  HiFi-GAN 声码器（VPC 2024 B6 同款）
│       └── asr/librispeech/exp/chain/bn_tdnnf_600h_vq_64/final.pt      64 MB  ASR-BN 提取器（VPC 2024 B6 同款，供 F0 回归器与声码器共用）
├── samples/                     # 4 条 16 kHz 单声道 wav（2 女 2 男）+ samples.json
└── outputs/                     # 运行产物（可删，重跑生成）
```

## 相对原版的改动

- 只复用原 `repro/` 里的推理部分（`api.py→pipeline.py`、`features.py`、`model.py`、`hifigan_synth.py→vocoder.py`），删掉训练（`train_*.py`）、预计算（`pre*.py`）、服务（`server.py`）、前端仓库、数据集、缓存、日志、拆分清单。
- 所有路径改为相对本文件夹解析（原版含 `D:/user/Desktop/论文复现` 硬编码）；`--cpu`/`--device` 参数真正生效；ECAPA 直接从本地目录加载，`HF_HUB_OFFLINE=1` 下实测可用。
- 默认样例直接读 `samples/*.wav`，不再依赖 `splits/libri_test.tsv` 和 `datasets/`。
- **修复"听不清"**：原 `repro/` 训练缓存用 wav2vec2 第 12 层、在线 `W2VBNExtractor` 取第 9 层（相关仅 0.30），F0 清浊抖动严重；统一后加平滑后处理。
- **F0 回归器说话人条件由 ECAPA-192（源说话人）改为目标说话人 247 维 one-hot**，与声码器共用同一份说话人表示；同验证集 VDA 87.05% → 89.68%（wav2vec2 版）。
- **回归器输入由 wav2vec2 768 维改为 B6 基模 VQ 前 256 维瓶颈**（权重 `f0_regressor_prevq.pt`）：VDA 89.68% → **93.09%**，GPE 24.32% → **23.81%**，FPE 20.10% → 19.65%；同时删掉 `wav2vec2-base-960h` 模型目录（包体 630 MB → 270 MB），全部特征都来自 VPC 2024 B6 组件。
- 中间还试过 B6 VQ 后 256 维（VDA 85.32 / GPE 28.50），量化损失了清浊判断，已被 pre-VQ 版取代。

## 说明与限制

- 这是**替代模型版**复现：F0 回归器输入 BN 用 VPC 2024 B6 ASR-BN 的 VQ 前 256 维（论文用 VPC 2022 ASR AM 的 TDNN-F BN 256 维），说话人条件用 247 人 one-hot（论文用 VPC x-vector 512 维），声码器用 SA-toolkit HiFi-GAN（论文用 AM-NSF），F0 标签用 SA-toolkit 的 torch 版 YAAPT（论文/2022 基线用 pYAAPT）。
- 验证口径说明：F0 回归器验证指标为闭集同说话人留出（247 人内），论文表 V 是开放集 VPC 测试集，两者不可直接比；论文表 V 区间 VDA 92.5–95.1% / GPE 24.6–41.8%。
- 说话人条件只覆盖这 247 位说话人（one-hot 闭集），自定义音频的随机目标也只能从这 247 人里选；说话人余弦相似度仅作参考（越小越不像原说话人）；没有做 VPC 官方 EER / WER 评测（缺官方攻击模型与评测 ASR）。
- 输出语音是「预测 F0 驱动的重合成」，不是对原波形变调。
- 平滑后处理不是总是有益：个别样例（如 03 在另一目标下）平滑后 WER 会升高，当前保留该后处理。
