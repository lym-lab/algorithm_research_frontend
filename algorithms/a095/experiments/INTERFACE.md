# A095 实验框架接口说明

本文件面向后续集成的小组成员，描述 `experiments/a095_experiments` 的稳定入口、
配置与产物格式。框架只调度官方 A095 仓库，不改论文算法、不训练模型；削波诊断与
幅值控制是独立、可关闭的实验模块。

## 1. 边界

- 输入：LibriSpeech wav + 文本、方法配置、官方权重与 HF 缓存；
- 处理：逐条子进程调用官方 `inference_v2.convert_voice_v2`，固定 seed/步数；
- 输出：音频、未截断 float 波形、逐条指标、聚合 CSV、图、Markdown 报告、元数据；
- 不负责：平台 FastAPI 服务（在 `platform/service`）、模型训练、主观听测。

## 2. 环境变量

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `A095_CORE_REPO` | `<repo>/voice-anon-simple/Projected CFG Anonymization` | 官方代码与权重根目录 |
| `A095_WORK_DIR` | `<repo>/work/experiments` | 下载、数据、结果根目录 |
| `A095_LIBRISPEECH_PARQUET` | `$A095_WORK_DIR/downloads/librispeech-validation-clean.parquet` | dev-clean parquet |
| `A095_SPEAKERS_TXT` | `$A095_WORK_DIR/metadata/SPEAKERS.TXT` | 官方说话人性别表 |
| `A095_WHISPER_DIR` | `$A095_WORK_DIR/models/whisper-small.en` | 本地 Whisper（WER） |
| `A095_ECAPA_DIR` | `$A095_WORK_DIR/models/ecapa-voxceleb` | 本地 ECAPA（第二说话人模型） |
| `A095_SSL_DTYPE` | 未设置（CPU=float32，CUDA=bfloat16） | 覆盖 HuBERT dtype；设为 `bfloat16` 回退官方 CPU 行为 |
| `HF_HOME` | `~/.cache/huggingface` | 官方模型缓存；GPU 机器必须提前准备 |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | 由 runner 设为 `1` | 防止实验中途联网 |

## 3. 命令行

```bash
cd experiments
PY=../.venv/bin/python

$PY -m a095_experiments.cli prepare-data [--data-dir DIR] [--protocol pilot|formal30] [--force]
$PY -m a095_experiments.cli list-methods [--methods-config FILE]
$PY -m a095_experiments.cli run  [--methods a,b] [--methods-config FILE] \
    [--device auto|cpu|cuda] [--per-gender N | --limit N] [--steps N] [--seed N] \
    [--threads N] [--workers N] [--timeout SEC] [--run-id ID] [--no-resume] [--skip-metrics]
$PY -m a095_experiments.cli metrics --run-dir DIR [--whisper-device cpu|cuda]
$PY -m a095_experiments.cli report  --run-dir DIR
$PY -m a095_experiments.cli all     # prepare-data + run + report（参数同 run）
$PY -m a095_experiments.cli audit-baseline [--data-dir DIR] [--steps N] \
    [--samples-per-gender N] [--workers N] [--seed N]
$PY -m a095_experiments.cli clip-study --run-dir DIR [--methods global,smooth21] \
    [--per-gender 3 | --samples id1,id2] [--controls raw,peak_norm,...] \
    [--workers N] [--force] [--skip-metrics]
$PY -m a095_experiments.cli analyze --run-dir DIR [--clip-dir DIR] [--out-dir DIR]
```

- `--device cuda` 不可用时直接报错；`auto` 按官方规则选择 CUDA > MPS > CPU。
- `--per-gender N` 取男、女各前 N 条；`--limit N` 按 manifest 顺序取前 N 条。
- 同一 `--run-id` 重跑默认按 `runs.jsonl` 中 `status=ok` 的记录跳过；失败项重试。
- 退出码：0 表示命令完成；单个推理失败会记录在 `runs.jsonl`，不会伪造成功。

## 4. Python API

```python
from pathlib import Path
from a095_experiments.runner import run_experiments, compute_metrics
from a095_experiments.report import generate_report

run_dir = run_experiments(
    data_dir=Path("../work/experiments/data_formal"),
    out_dir=None,               # 默认 work/experiments/results/<run_id>
    method_ids="original,seedvc,global,token,smooth21,rt_smooth21_fixed,rt_only,nort_cfg,nort_smooth21",
    methods_config_path=Path("configs/methods_formal.json"),
    device="cpu",               # auto | cpu | cuda
    steps=30,
    seed=1234,
    per_gender=None,            # 或 limit=...
    threads=2,
    workers=3,
    timeout=2400,
    run_id="formal30_20261121_cpu",
    resume=True,
    skip_metrics=False,
)
compute_metrics(run_dir, whisper_device="cpu")
generate_report(run_dir)
```

削波研究：

```python
from a095_experiments.amplitude import run_clip_study

study_dir = run_clip_study(
    run_dir=Path("../work/experiments/results/formal30_20261121_cpu"),
    method_ids="global,smooth21",
    per_gender=3,               # 或 samples="ls_m174,..."
    controls=None,              # 默认 7 种
    workers=2,
    force=False,
)
```

最终分析（不重跑推理）：

```python
from a095_experiments.analysis import analyze_run

analysis_md = analyze_run(
    run_dir=Path("../work/experiments/results/formal30_20261121_cpu"),
    clip_dir=None,              # 默认 <run-dir>/clip_study
    out_dir=None,               # 默认 <run-dir>/analysis
)
```

单条推理入口（供其他工具调用）：

```bash
python a095_experiments/infer_entry.py \
  --repo "<官方仓库>" --source in.wav --target source.wav --ar-target ref.wav \
  --out out.wav --raw-out out.npy --meta-out meta.json \
  --projection smooth --smooth-kernel 21 --steps 30 --cfg1 1.1 --cfg2 2.8 \
  --convert-style true --anonymization-only false \
  --stage2-zero-condition true|false --vocoder-clamp true|false \
  --seed 1234 --device cpu
```

成功时 `meta.json` 含 `status=ok`、实际 `device/dtype`、输出/raw sha256、时长、
`inference_seconds`、AR/CFM/声码器调用诊断（`target_tokens`、`random_voice_effective`、
`preclamp_stats` 等）与生效配置；失败时 `status=error` 并以非 0 退出。

## 5. 方法配置

`configs/methods_formal.json`（节选）：

```json
{
  "defaults": {"diffusion_steps": 30, "seed": 1234, "length_adjust": 1.0, "top_p": 0.9,
               "temperature": 1.0, "repetition_penalty": 1.0, "smooth_kernel": 21,
               "convert_style": true, "anonymization_only": false,
               "stage2_zero_condition": null, "vocoder_clamp": true},
  "methods": [
    {"id": "seedvc", "label": "Seed-VC Baseline", "kind": "infer",
     "target": "source", "ar_target": "none", "convert_style": true,
     "anonymization_only": true, "projection_mode": "smooth",
     "scale1": 0.7, "scale2": 0.7},
    {"id": "smooth21", "label": "Smooth-21", "kind": "infer",
     "target": "source", "ar_target": "random_pool", "convert_style": true,
     "projection_mode": "smooth", "smooth_kernel": 21,
     "scale1": 1.1, "scale2": 2.8},
    {"id": "nort_smooth21", "label": "No-RT + Smooth-21", "kind": "infer",
     "target": "source", "ar_target": "none", "convert_style": true,
     "anonymization_only": true, "stage2_zero_condition": false,
     "projection_mode": "smooth", "smooth_kernel": 21,
     "scale1": 1.0, "scale2": 3.0}
  ]
}
```

字段：

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `kind` | `copy` / `infer` | `copy` 直接复制 source（Original），不需要任何 target |
| `target` | `source` / `ar_ref` / `random_pool` / 路径 | CFM prompt/style 音色参考 |
| `ar_target` | `source` / `ar_ref` / `random_pool` / `none` / 路径 | AR 上下文；`none` 时不传外部 AR 目标 |
| `convert_style` | bool | 是否走 AR 内容生成 |
| `anonymization_only` | bool | 官方内置匿名分支：AR 零目标 + CFM random_voice |
| `stage2_zero_condition` | null / bool | 实验钩子；覆盖 CFM `random_voice`，用于两阶段解耦 |
| `vocoder_clamp` | bool | 官方默认 true；false 仅用于削波诊断 |
| `projection_mode` | `global` / `token` / `smooth` | 官方投影模式 |
| `smooth_kernel` | int | smooth 模式的卷积核 |
| `scale1` / `scale2` | float | 官方 `intelligibility_cfg_rate` / `similarity_cfg_rate` |

新增方法只需追加配置；不要为此修改官方 `cfm.py`。

## 6. 数据清单 `manifest.json`

pilot 与 formal30 的 schema 不同：pilot 为 `a095.librispeech.manifest.v1`，包含
`ar_refs` 与男女交叉配对；formal30 为 `.v2`，包含 `protocol`、`target_pool`，没有
`ar_refs`。

formal30 关键字段：

```json
{
  "schema": "a095.librispeech.manifest.v2",
  "protocol": {"name": "formal30", "eval_per_gender": 15,
               "eval_seconds": [5.0, 10.0], "pool_per_gender": 5,
               "target_policy": "seeded uniform random pool sample per source"},
  "license": {"name": "CC BY 4.0"},
  "source": {"parquet_sha256": "...", "speakers_txt_sha256": "..."},
  "samples": [{"id": "ls_m174", "speaker_id": "174", "gender": "M",
               "transcript": "...", "duration_sec": 7.03,
               "path": "...", "sha256": "..."}],
  "target_pool": [{"id": "tgt_m5694", "speaker_id": "5694", "gender": "M",
                   "duration_sec": 4.565, "path": "...", "sha256": "..."}]
}
```

`prepare-data --protocol formal30 --data-dir ...` 以确定性规则生成 30 名不同说话人
（15 男 15 女）与 10 条目标池；同一 source 的随机目标由 `seed:source_id` 固定，
跨方法一致。

## 7. 运行产物

```text
results/<run_id>/
├── run.json                  # schema、设备、种子、样本、源码/配置哈希、argv
├── runs.jsonl                # 每条推理一行；status=ok/error/timeout
├── meta/<method>__<sample>.json
├── audio/<method>/<sample>.wav
├── raw/<method>/<sample>.npy # 声码器 clamp 前的 float 波形
├── logs/<method>__<sample>.log
├── resources/<method>__<sample>.csv   # elapsed_sec,rss_mb,gpu_used_mb
├── metrics.csv / metrics.json         # 逐条指标 + 转写
├── summary.csv                        # 按方法均值/标准差
├── figures/*.png                      # 波形/频谱/指标/消融/诊断
├── report.md
├── analysis/                          # 仅在运行 analyze 后出现
│   ├── analysis.md
│   ├── completeness.json
│   ├── method_stats.csv / paired_vs_*.csv
│   ├── model_agreement*.csv
│   ├── ablation_*.csv
│   ├── clip_*.csv
│   └── figures/*.png
└── clip_study/                        # 仅在运行 clip-study 后出现
    ├── clip_study.csv / .json / .md
    ├── clip_diagnosis.csv
    ├── audio/<method>__<sample>/<control>.wav
    └── figures/*.png
```

`runs.jsonl` / `metrics.csv` 主要字段：`method_id`、`sample_id`、`speaker_id`、
`gender`、`transcript`、`cam_similarity`、`ecapa_similarity`、`wer`、`duration_ratio`、
`clipped_ratio`、`rms_dbfs`、`peak_dbfs`、`output_lufs`、`source_lufs`、
`raw_peak`、`raw_abs_gt1_ratio`、`vocoder_preclamp_peak_max`、
`cfm_output_mel_abs_mean`、`inference_seconds`、`wall_seconds`、`peak_rss_mb`、
`peak_gpu_mem_mb`、`output_sha256`、`metric_status`。语料级 WER 在 `summary.csv` /
报告中按方法聚合。

## 8. 复现与公平性约定

- 同一 run 内所有方法共享样本、随机 AR 目标、seed、扩散步数与线程数；
- Original 是 source 的字节复制，推理耗时/RSS 记为 0；
- Seed-VC 基线走官方内置匿名分支（AR 零目标 + CFM random_voice），不是 A095
  参数的 CFG 等价物；因果行为由 `audit-baseline` 的 12 项不变量验证；
- 2×2 消融固定 `scale2=3.0`，只改变 AR 外部目标与投影项，用于归因；
- 子进程单独设置 `torch/numpy/random` 种子，但 AR/扩散采样不保证逐字节复现；
  正式实验应多种子重复并报告均值±标准差；
- 削波研究的 `vocoder_clamp=false` 与幅值控制只写入 `clip_study/`，不覆盖官方结果。

## 9. 已知限制

- CPU 单条 5–10 秒语音约数分钟；pilot 仅验证管线，不构成论文结论；
- CAM++/ECAPA/WER 是客观代理指标，未做主观 MOS；
- GPU 路径尚未实测，加载参数与验证清单见 `GPU_COMPATIBILITY.md`。
