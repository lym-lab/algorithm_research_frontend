# A095 基础实验框架

本目录把 A095（官方 Seed-VC V2 + Projected CFG）的基础对比实验整理为独立、可复用的
批量脚本。算法仍由官方仓库执行，本框架只负责数据准备、方法配置、推理调度、指标计算与
报告生成，不修改论文核心算法、不训练模型。削波诊断与自适应幅值控制是明确标注的
**自主改进实验**，不改变官方方法的输出文件。

当前阶段（2026-11-21）：正式 30 条实验已完成（9 方法 × 30 样本 = 270 对，含
240 次推理与 30 条 Original），完整性核验 20/20、Seed-VC 内置匿名基线因果审计
12/12 通过。正式报告、统计分析与削波控制结果分别位于
`../work/experiments/results/formal30_20261121_cpu/` 的 `report.md`、`analysis/`、
`clip_study/`，可分发证据包位于 `../work/evidence/formal30_20261121_cpu/`。
本阶段不创建 PR、不单独正式部署，结果随小组统一提交。

## 1. 目录

```text
experiments/
├── a095_experiments/           # Python 包
│   ├── prepare_data.py         # pilot 10 条 / formal30 30 条 + 随机目标池
│   ├── infer_entry.py          # 单次推理入口（种子、诊断探针、官方 convert_voice_v2）
│   ├── runner.py               # 批量调度、CPU/GPU、RSS/显存、断点续跑
│   ├── metrics.py              # CAM++、ECAPA、Whisper WER、LUFS、削波/电平/时长
│   ├── amplitude.py            # 削波受控诊断 + 自适应幅值控制（自主改进）
│   ├── audit.py                # 内置匿名基线的因果审计
│   ├── analysis.py             # 完整性核验、配对统计、一致性与消融分析
│   ├── report.py               # CSV、波形、频谱、指标、消融、诊断图、Markdown
│   └── cli.py                  # 命令行入口
├── configs/methods.json        # pilot 5 种方法
├── configs/methods_formal.json # 正式 9 种方法（含 2×2 消融）
├── scripts/
│   ├── fetch_whisper_small_en.sh
│   ├── fetch_librispeech_dev_clean.sh
│   ├── fetch_ecapa_voxceleb.sh
│   └── run_cpu_pilot.sh
├── tests/                      # WER/削波/方法配置/幅值控制单元测试
├── requirements.txt
├── GPU_COMPATIBILITY.md        # CPU 内存补丁的 GPU 兼容性审查
├── INTERFACE.md                # CLI / Python API / 配置与产物格式
└── README.md
```

运行产物统一放在 `../work/experiments/`（不进版本库）：

```text
work/experiments/
├── downloads/                  # LibriSpeech parquet
├── metadata/SPEAKERS.TXT
├── models/whisper-small.en/    # 约 967 MB
├── models/ecapa-voxceleb/      # 独立说话人识别模型（对比 CAM++）
├── data/                       # pilot：10 条评测、2 条 AR 参考
├── data_formal/                # formal30：30 条评测、10 条随机目标
├── audit/<audit_id>/           # 基线因果审计 JSON
└── results/<run_id>/           # audio/raw/logs/meta/resources/metrics/figures/report
```

## 2. 环境

Python 环境复用仓库根目录的 `.venv`（torch 2.4.0；CPU 机器为 `+cpu` 轮子）。

```bash
# 在 A095-reproduction 根目录
# torch/torchaudio 先按主机选择 CPU 或 CUDA 轮子（requirements.txt 顶部有命令）
.venv/bin/pip install -r experiments/requirements.txt
```

首次使用需已有 A095 权重（`voice-anon-simple/Projected CFG Anonymization/pretrained`
与 Hugging Face 缓存），准备方式见 `../platform/README.md` 第 6 节。

官方流式分支用 `pydub` 导出一小段 MP3，需要 `ffmpeg`。本仓库 `.venv` 通过
`imageio-ffmpeg` 提供 `.venv/bin/ffmpeg`；批量 runner 会自动把该目录加入子进程
`PATH`。若单独调用 `infer_entry.py`，请自行确保 `.venv/bin` 在 `PATH` 中。

CPU 上官方 HuBERT 默认 bfloat16 极慢，`modules/astral_quantization/default_model.py`
已改为 CPU 默认 float32（GPU/CUDA 路径仍为 bfloat16）。设置 `A095_SSL_DTYPE=bfloat16`
可回退到原行为；该改动属于运行性能适配，不改变模型权重或算法。

### 2.1 模型与数据下载

```bash
bash experiments/scripts/fetch_whisper_small_en.sh          # WER
bash experiments/scripts/fetch_ecapa_voxceleb.sh            # 独立 ECAPA 说话人嵌入
bash experiments/scripts/fetch_librispeech_dev_clean.sh     # dev-clean + SPEAKERS.TXT
```

脚本从 `hf-mirror.com` 分块下载并校验大小与 sha256；本机无法直连 huggingface.co。
Whisper 输出到 `work/experiments/models/whisper-small.en/`，ECAPA 输出到
`work/experiments/models/ecapa-voxceleb/`。

## 3. 数据协议

### 3.1 pilot（10 条，管线验证）

`prepare-data` 默认生成 pilot：

- 评测集：dev-clean 中男、女各取 speaker id 最小的 5 个说话人（10 人、10 条）；
- 每条 2.0–5.0 秒，优先接近 3.5 秒；
- AR 参考：男女各取评测集之后的第 6 个说话人，3.0–6.0 秒，男女交叉配对。

```bash
cd experiments
../.venv/bin/python -m a095_experiments.cli prepare-data
```

### 3.2 formal30（30 条，正式实验）

```bash
../.venv/bin/python -m a095_experiments.cli prepare-data \
  --protocol formal30 --data-dir ../work/experiments/data_formal
```

- 评测集：每性别按 speaker id 升序取前 15 名有 5–10 秒语音的说话人，共 30 名
  不同说话人、每人一条完整句，选最接近 7.0 秒的候选；
- 随机 AR 目标池：每性别再取 5 名未参与评测的说话人（共 10 条，3–6 秒，接近 4.5 秒）；
- 每条 source 用 `random.Random(f"{seed}:{sample_id}")` 从同性别目标池抽取一个目标，
  同一 source 在 Global/Token/Smooth-21/消融方法中复用同一目标；
- 选择规则、来源、sha256、许可证写入 `work/experiments/data_formal/manifest.json`。

当前 30 条评测语音时长 6.77–7.26 秒，30 名说话人（15 男 15 女），目标池 10 条。

## 4. 方法配置

pilot 配置在 `configs/methods.json`；正式实验使用 `configs/methods_formal.json`。
A095 预设与官方 `run.sh` 一致：CFM prompt/style 使用 source，AR 上下文使用随机目标，
`convert_style=true`。

| 方法 | kind | target (CFM) | AR 目标 | anonymization_only | 投影 | scale1 | scale2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | copy | — | — | — | — | — | — |
| Seed-VC Baseline | infer | source | none | true | 无（random_voice 分支） | 0.7 | 0.7 |
| Global | infer | source | random_pool | false | global | 1.2 | 2.9 |
| Token | infer | source | random_pool | false | token | 0.1 | 1.3 |
| Smooth-21 | infer | source | random_pool | false | smooth, k=21 | 1.1 | 2.8 |

### 4.1 Seed-VC 原生 Baseline 的因果核查

基线**不是**“把 A095 的 scale1 设为 0 的 CFG 等价物”。它走官方内置匿名分支：

- AR 第一阶段：`anonymization_only=true` 时 `ar.generate(cond, zeros)`，不使用任何
  外部 AR 上下文；
- CFM 第二阶段：`random_voice=true`，estimator 的 prompt/style 输入被替换为零，
  仅保留条件内容 `mu` 与 cfg1；
- 因而 cfg2、projection 在该分支不参与计算，target 音频只影响未使用的 prompt/style。

为确认这些行为，`a095_experiments/audit.py` 对基线与扰动输入做配对重跑（同 seed、
同步数、原始 float 波形 sha256 比较），检查 12 项不变量：

1. 提供两个不同的外部 AR target，输出波形与 base 完全一致；
2. 所有 AR 调用记录 `target_tokens=0`、`uses_external_target=false`；
3. 改变 cfg2（0.7→2.8）输出不变；
4. 改变 projection（smooth→token）输出不变；
5. 强制 `stage2_zero_condition=false` 后输出必须改变（证明零条件是真实生效的）；
6. 改变 CFM target（source→pool）输出必须改变；
7. cfg1 取 0.2/1.2 时输出均改变；
8. `convert_style=false` 时 AR 调用次数为 0。

```bash
../.venv/bin/python -m a095_experiments.cli audit-baseline \
  --data-dir ../work/experiments/data_formal --steps 5 --samples-per-gender 1
```

2026-11-21 在 formal30 上运行结果：**12/12 PASS**，审计 JSON 保存在
`work/experiments/audit/<audit_id>/baseline_audit.json`；正式报告的“基线因果审计”
一节会在 manifest 哈希匹配时自动引用该文件。

### 4.2 两阶段 2×2 消融

固定 `scale2=3.0`，分别验证“随机目标条件（RT）”与“Projected CFG（投影）”的贡献：

| 方法 | AR 外部目标 | CFM 条件 | 投影 scale1 | scale2 |
| --- | --- | --- | --- | --- |
| `nort_cfg` | 无（内置匿名 AR） | source prompt/style | 0.0 | 3.0 |
| `nort_smooth21` | 无 | source prompt/style | 1.0 | 3.0 |
| `rt_only` | random_pool | 同官方 | 0.0 | 3.0 |
| `rt_smooth21_fixed` | random_pool | 同官方 | 1.0 | 3.0 |
| `smooth21` | random_pool | 同官方 | 1.1 | 2.8 |

`nort_*` 通过 `anonymization_only=true` + `stage2_zero_condition=false` 实现：
AR 无外部目标，但 CFM 保留 source prompt/style，从而把“随机目标条件”单独分离出来。
四格均使用 `smooth` 投影与 kernel 21；`scale1=0` 使投影项权重为 0（等价关闭），
`scale1=1.0` 使其生效，因此该因子衡量投影项本身的贡献。`smooth21` 是完整 A095
的论文调参参考；四格消融用于归因，不替代官方结果。

### 4.3 公平性

- 同一批 30 条 source、同一随机目标、同一 seed、30 步、相同线程数；
- 每种方法使用其官方默认系数（A095 预设来自 `run.sh`，基线来自 Seed-VC 默认 CFG）；
- 方法本身的计算路径不同（基线不走外部 AR/投影，A095 走 AR + 投影），这是方法差异；
- 同一配置重复运行不会逐字节复现（AR/扩散采样），正式实验应多种子重复并报告
  均值±标准差。

## 5. 运行

### 5.1 CPU pilot（已完成）

```bash
cd experiments
../.venv/bin/python -m a095_experiments.cli all \
  --device cpu --per-gender 1 --steps 30 --seed 1234 \
  --run-id cpu_pilot_20261120
```

2 条样本 × 5 方法、30 步、seed 1234，全部成功（10/10 条指标）。真实产物归档在
`../work/evidence/delivery/experiments/`。pilot 只用于验证管线：WER 分辨率不足，
A095 输出存在 2.4–6.2% 削波，不作为方法优劣结论。

### 5.2 CPU 正式批量（已完成）

```bash
cd experiments
../.venv/bin/python -m a095_experiments.cli run \
  --data-dir ../work/experiments/data_formal \
  --methods-config configs/methods_formal.json \
  --methods original,seedvc,global,token,smooth21,rt_smooth21_fixed,rt_only,nort_cfg,nort_smooth21 \
  --device cpu --steps 30 --seed 1234 --workers 3 --threads 2 \
  --timeout 2400 --run-id formal30_20261121_cpu
```

`--device auto` 时由官方 `inference_v2.py` 自动选择 CUDA > MPS > CPU；请求
`--device cuda` 时若不可用会直接报错，不会静默退回 CPU。GPU 兼容性审查见
`GPU_COMPATIBILITY.md`。

正式运行结果（`formal30_20261121_cpu`）：

- 270/270 对成功：240 次推理 + 30 条 Original 字节复制；30 条首轮 Original 报错
  均由 resume 覆盖，无未解决错误、重复成功或指标失败；
- 所有 240 条推理输出为 22050 Hz，30 条 Original 为 16000 Hz；采样率、时长与
  metrics 记录逐文件一致，未发现 24 kHz 输出；指标在全部输出写完后统一重算；
- Smooth-21 相对 Seed-VC Baseline：CAM++ 相似度 -0.044（95% CI [-0.069, -0.019]），
  ECAPA +0.004（区间跨 0），逐句 WER +0.021（区间跨 0），语料 WER +0.017
  （bootstrap 区间 [0.000, 0.037]），PCM16 削波率 6.19% vs 0.15%；
- 固定 scale2=3.0 的 2×2 消融中，RT 主效应不显著；投影项使 CAM++ 相似度升高
  （No-RT +0.015、RT +0.011，均 p<0.01），未显示隐私收益；
- 完整数字、配对置信区间、逐样本明细与局限见
  `../work/experiments/results/formal30_20261121_cpu/analysis/analysis.md`。

### 5.3 断点续跑与分步执行

```bash
# 只跑推理（不计算指标）
../.venv/bin/python -m a095_experiments.cli run --run-id demo --per-gender 1 --skip-metrics
# 补算指标
../.venv/bin/python -m a095_experiments.cli metrics --run-dir ../work/experiments/results/demo
# 生成报告
../.venv/bin/python -m a095_experiments.cli report --run-dir ../work/experiments/results/demo
# 最终科学性检查与统计分析
../.venv/bin/python -m a095_experiments.cli analyze --run-dir ../work/experiments/results/demo
```

默认按 `runs.jsonl` 中 `status=ok` 的记录跳过已完成项；失败项会重试，成功项不会覆盖。

### 5.4 削波受控研究

```bash
../.venv/bin/python -m a095_experiments.cli clip-study \
  --run-dir ../work/experiments/results/formal30_20261121_cpu \
  --methods global,smooth21 --per-gender 3 --workers 2
```

该命令在固定子集（前 3 男 + 前 3 女，按 manifest 顺序，不按结果挑选）上，用完全
相同的 seed/步数/随机目标重生成 `vocoder_clamp=false` 的未截断 float 波形，然后离线
应用 7 种控制并统一计算指标。官方已成功的 clamped 输出和指标不会被覆盖；研究产物
写入 `<run-dir>/clip_study/`。

正式 run 完成 6 样本 × 2 方法 × 7 控制共 84 行：未截断峰值 1.61–1.87，
`|x|>1` 比例 4.0–9.0%；`peak_norm`、`limiter`、`loudness_peak` 均把 PCM16 削波
降到 0%，且 WER 不变；但 CAM++ 相似度相对 raw 略有升高（+0.011 至 +0.022），
ECAPA 变化不显著。即：削波是可消除的工程伪影，但该子集上没有带来隐私或内容
收益，报告如实保留这一负面结果（详见 `clip_study/clip_study.md` 与
`analysis/analysis.md` 第 5 节）。

### 5.5 最终科学性检查与统计分析

```bash
../.venv/bin/python -m a095_experiments.cli analyze \
  --run-dir ../work/experiments/results/formal30_20261121_cpu
```

`analyze` 不重跑推理，只读取 `run.json`、`runs.jsonl`、`metrics.json`、音频头与
`clip_study/`，输出到 `<run-dir>/analysis/`：

- `completeness.json`：270 对完整性、重复/缺失、失败覆盖、配置与 AR/零条件行为、
  Original 字节一致性、采样率/时长一致性、指标新鲜度、clip study 一致性；
- `method_stats.csv`、`paired_vs_original.csv`、`paired_vs_seedvc.csv`：均值、
  标准差、t 分布 95% CI、逐样本配对差、Cohen's dz、语料 WER 及 bootstrap CI；
- `paired_samples_vs_original.csv` / `paired_samples_vs_seedvc.csv`：逐方法×样本×
  指标的配对明细（两列原值 + delta），可直接复核每个配对；
- `model_agreement.csv` / `model_agreement_directions.csv`：CAM++ 与 ECAPA 的
  Pearson/Spearman、Bland-Altman 界限、方法内相关与隐私方向一致性；
- `ablation_cells.csv` / `ablation_contrasts.csv`：2×2 单元、主效应、交互效应与
  调优系数对照（含配对 CI）；
- `clip_summary.csv` / `clip_paired_vs_raw.csv` / `clip_diagnostics.csv`：削波控制
  的削波率、CAM++/ECAPA、WER、响度及相对 raw 的配对变化；
- `figures/`：方法均值 CI、相对 Seed-VC 配对差、模型一致性、消融森林图、控制对比；
- `analysis.md`：以上内容的可读报告与限制说明。

脚本仅做统计与核验，不修改任何官方音频、指标或方法结果。

可分发证据包（正式报告、最终分析、全部报告图、代表音频与 raw、基线审计、
个人模块报告、逐文件 sha256）位于 `../work/evidence/formal30_20261121_cpu/`。

## 6. 指标

| 指标 | 定义 |
| --- | --- |
| CAM++ 相似度 | 源与输出的 CAM++ 说话人嵌入余弦；自比 1.0，越低表示越不相似 |
| ECAPA 相似度 | 源与输出的 ECAPA-VoxCeleb 嵌入余弦，独立于 CAM++ 的第二说话人模型 |
| Whisper WER | whisper-small.en 贪心转写 vs LibriSpeech 转写；小写、去标点后的词错误率 |
| 语料级 WER | 整个方法/性别子集上 `总编辑距离 / 总参考词数`，与逐句平均 WER 分开报告 |
| 推理耗时 | 子进程内模型加载 + 推理 + 写盘的秒数；另有子进程墙钟 |
| 资源占用 | 0.5 秒采样进程组 RSS 峰值；GPU 运行时另采样计算进程显存峰值 |
| 削波率 | PCM16 解码音频中 `\|x\| >= 0.999` 的样本比例；同时记录峰值 dBFS |
| 浮点削波 | 未截断 float 波形中 `\|x\| > 1` 的比例、raw peak、声码器 clamp 前 peak |
| 响度 | 源/输出/raw 的 LUFS（pyloudnorm，ITU-R BS.1770） |
| 音频时长 | 输出/输入时长及比值 |

指标定义与平台服务 `metrics.json` 的 CAM++/音频统计口径一致；ECAPA、WER、LUFS、
raw float 统计为本实验新增。`Original` 的 CAM++/ECAPA 恒为 1.0（源对自身）。

## 7. 削波诊断与自适应幅值控制（自主改进）

### 7.1 已确认的削波来源

对 pilot 与 formal30 输出的受控诊断（关闭声码器 clamp 重生成、探针记录中间张量）显示：

- 官方 2 步与 30 步运行的**输出 float 峰值已恰为 1.0**（内部 clamp 生效），PCM16 导出不是根因；
- BigVGAN `conv_post` 输出（clamp 前）峰值达 1.66–2.08，随后被模块内
  `torch.clamp(x, -1, 1)` 硬截断（`use_tanh_at_final=false`）；
- formal30 的 240/240 条推理输出均出现 clamp 前峰值 >1（均值 1.18–1.80，最大
  1.969），官方 PCM16 削波率：Seed-VC 0.15%、Token 1.22%、其余方法 6.19–8.47%；
- CFM 输出 mel 电平并未异常升高（abs mean 2.37，低于源/目标 mel 的 5.78）；
- 输出 LUFS 比源高约 17 dB（-5.4 vs -22.3）——根因是声码器输出电平过高后触发硬 clamp。

### 7.2 控制方案

所有控制都作用在**未截断 float 波形**上，原始算法结果保留不变：

| 控制 | 类型 | 说明 |
| --- | --- | --- |
| `raw` | 诊断 | 不削波、不缩放，定位真实峰值 |
| `clamp_full` | 诊断 | 整段一次性 ±1 硬截断，对比逐块 clamp |
| `peak_norm` | 控制 | 仅当 peak>0.99 时按 0.99/peak 缩放 |
| `limiter` | 控制 | 5 ms 前瞻 / 40 ms 释放、阈值 0.99 的限幅器 |
| `loudness_match` | 对照 | 仅匹配源 LUFS，不做峰值保护（反例） |
| `loudness_peak` | 主候选 | 匹配源 LUFS，并以 0.99 峰值约束增益 |
| `loudness_limiter` | 控制 | 匹配源 LUFS 后再限幅 |

研究输出：逐 (method, sample, control) 的 `clip_study.csv`、`clip_diagnosis.csv`、
`clip_study.json`、`clip_study.md`，以及控制指标对比图、改进前后波形对比图
（含放大到未截断峰值的局部）、`diagnosis_mel_vs_peak.png`。结论必须由正式 run 的
真实数据生成；不预设 `loudness_peak` 一定更优。

## 8. 输出

`work/experiments/results/<run_id>/`：

- `metrics.csv` / `metrics.json`：逐 (method, sample) 全部数值与转写；
- `summary.csv`：按方法聚合的均值/标准差（含逐句与语料级 WER）；
- `figures/waveforms_<sample>.png`、`spectrograms_<sample>.png`；
- `figures/metric_*.png`：CAM++、ECAPA、WER、语料 WER、时长比、削波率、
  clamp 前峰值、推理时间、峰值 RSS、LUFS 等；
- `figures/ablation_2x2.png`：2×2 消融对比；
- `figures/clipping_diagnosis.png`：mel 电平 vs clamp 前峰值、源/输出 LUFS 对角线；
- `report.md`：表格、图表、基线审计、协议与限制；
- `analysis/`：最终完整性核验、配对统计、模型一致性、消融与控制分析的
  `analysis.md`、`completeness.json`、CSV 与 `figures/`；
- `audio/<method>/<sample>.wav`：真实输出音频，可直接试听；
- `raw/<method>/<sample>.npy`：声码器 clamp 前的 float 波形；
- `resources/*.csv`：推理过程 RSS/显存时间序列；
- `run.json`：设备、种子、步数、数据/配置/核心源码哈希。

`clip_study/` 下另有 `audio/<method>__<sample>/<control>.wav`（float 与 PCM16）及
对应 `*.npy`。

## 9. 集成接口

完整字段与示例见 `INTERFACE.md`。摘要：

- 单条推理：`a095_experiments/infer_entry.py`，参数与官方 `inference_v2.py` 对齐，
  额外支持 `--device`、`--seed`、`--raw-out`、`--meta-out`、`--vocoder-clamp`、
  `--stage2-zero-condition`；
- 批量 Python API：`from a095_experiments.runner import run_experiments`；
- 削波研究 API：`from a095_experiments.amplitude import run_clip_study`；
- 最终分析 API：`from a095_experiments.analysis import analyze_run`；
- 路径通过 `A095_CORE_REPO`、`A095_WORK_DIR`、`A095_WHISPER_DIR`、`A095_ECAPA_DIR` 覆盖；
- 平台 FastAPI 服务仍是 `../platform/service`，与本实验框架相互独立。

## 10. 复现来源与哈希

`run.json` 的 `provenance.core_files` 记录以下官方文件哈希；本实验只修改了两处
运行适配，其余核心算法文件保持官方内容：

| 文件 | sha256 | 状态 |
| --- | --- | --- |
| `inference_v2.py` | `d11a317e…caa95e` | 官方 |
| `modules/v2/vc_wrapper.py` | `3e8e6651…ec7c07` | 官方 |
| `modules/v2/cfm.py` | `f7c61f10…43265e` | 官方 |
| `modules/bigvgan/bigvgan.py` | `426f78b6…c6264` | 增加 `clamp_output` 诊断开关（默认官方行为） |
| `modules/astral_quantization/default_model.py` | `77c5469e…c63aea` | CPU 默认 fp32（可用环境变量回退） |

数据与配置哈希随每次 run 写入 `run.json`；正式报告引用同一 manifest 哈希的审计文件。

## 11. 验证

```bash
cd experiments
../.venv/bin/python -m unittest discover -s tests -v   # 24 项：WER/指标/幅值控制/统计分析
```

## 12. 限制

- 未训练模型、未修改论文算法；推理行为由官方仓库决定，实验钩子只记录张量统计、
  切换声码器 clamp 与覆盖 `random_voice` 开关（仅消融用）。
- CAM++、ECAPA、WER 是客观指标，不等同主观匿名性评估；未做人工听测 MOS。
- CPU pilot 结果只用于验证管线与统计口径，不作为论文结论。
- A095 输出削波与高响度是真实问题；控制方案的效果需由正式 clip study 数据判断，
  当前不预设结论。
- 本机无法直连 HuggingFace；镜像下载脚本已固化哈希校验。
- GPU 路径尚未实测，只有静态审查；验证清单见 `GPU_COMPATIBILITY.md`。
- 官方管道输出 22050 Hz，Original 保留源音频 16000 Hz，比较时按秒数而非采样点数。
- 本阶段未提交 PR、未单独部署。
