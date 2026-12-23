# A095 正式实验证据包（formal30_20261121_cpu）

- 生成时间：2026-11-21T12:57:43+00:00
- run：`formal30_20261121_cpu`；设备 `cpu`；30 步；seed `1234`；30 条样本 × 9 方法。
- 数据清单 sha256：`cad693aefc8069154ef352b04e88467fc8c0264a63a8372fa307393fd7bf4e4d`
- 方法配置 sha256：`ab324a0bb7c8ebf3c634b94a42a40800b5e6117e0c255fb41f62a341e9cea401`

## 完整性结论

- 总体判定：**PASS**；失败检查 0 项：无。
- 期望 270 对（推理 240 + Original 30）；实际成功 270 对。
- 削波控制研究：`pass`；`clip_study.csv` 84 行。

逐项结果见 `checks.csv` 与 `analysis/completeness.json`。

## 关键结果

- Smooth-21 相对 Seed-VC Baseline：CAM++ -0.044 [-0.069, -0.019]（p=0.001，dz=-0.661），ECAPA +0.004 [-0.018, +0.025]，逐句 WER +0.021 [-0.004, +0.046]，语料 WER +0.017 [0.000, 0.037]，PCM16 削波 6.19% vs 0.15%。
- CAM++ 与 ECAPA 的逐句相关约 0.10，7 个非基线推理方法相对基线的方向全部不一致；隐私结论只被 CAM++ 支持。
- 固定 scale2=3.0 的 2×2 消融：RT 主效应不显著；投影项使 CAM++ 升高（No-RT +0.015、RT +0.011，p<0.01），未显示隐私收益。
- 削波：240/240 条推理输出 clamp 前峰值 >1；7 种控制可把削波降到 0%、WER 不变，但 CAM++ 略升（+0.011 至 +0.022），没有隐私/内容收益。
- 完整数字与负面结果见 `PERSONAL_MODULE_REPORT.md`、`analysis/analysis.md`、`clip_study/clip_study.md`；本包不预设改进有效。

## 目录

- `PERSONAL_MODULE_REPORT.md`：个人模块报告（基础完成度 + 创新加分）；
- `report/`：正式报告、metrics/summary CSV、run.json、运行日志；
- `analysis/`：最终科学性检查、配对统计、CAM++/ECAPA 一致性、2×2 消融、削波分析、图；
- `report/figures/`：正式报告引用的全部图（30 条波形/频谱、指标、消融、削波）；
- `clip_study/`：削波控制表、诊断、图与所选音频变体；
- `audit/`：与正式 manifest 匹配的 Seed-VC 内置匿名基线因果审计；
- `provenance/`：数据清单、方法配置、run 参数与核心文件哈希、样本表；
- `audio/`：代表音频（源、9 方法、削波控制变体）与 `index.csv`（含 sha256）；
- `raw/`、`meta/`、`logs/`：代表样本的声码器前 float 波形、诊断元数据与日志；
- `checksums.sha256`：本包全部文件的 sha256。

## 代表音频选择规则

按 manifest 顺序取首位男声与首位女声（不依据结果挑选），包含全部方法输出；削波控制额外包含 `raw`、`peak_norm`、`limiter`、`loudness_peak` 四种。完整的 270 条官方输出与 raw 波形保留在 run 目录中，本包只复制代表样本以控制体积。

## 复现命令

```bash
cd /root/research/A095-reproduction/experiments
../.venv/bin/python -m a095_experiments.cli run --data-dir ../work/experiments/data_formal \
  --methods-config configs/methods_formal.json \
  --methods original,seedvc,global,token,smooth21,rt_smooth21_fixed,rt_only,nort_cfg,nort_smooth21 \
  --device cpu --steps 30 --seed 1234 --workers 3 --threads 2 --timeout 2400 \
  --run-id formal30_20261121_cpu
../.venv/bin/python -m a095_experiments.cli metrics --run-dir ../work/experiments/results/formal30_20261121_cpu
../.venv/bin/python -m a095_experiments.cli clip-study --run-dir ../work/experiments/results/formal30_20261121_cpu \
  --methods global,smooth21 --per-gender 3 --workers 2
../.venv/bin/python -m a095_experiments.cli report --run-dir ../work/experiments/results/formal30_20261121_cpu
../.venv/bin/python -m a095_experiments.cli analyze --run-dir ../work/experiments/results/formal30_20261121_cpu
../.venv/bin/python -m a095_experiments.cli audit-baseline --data-dir ../work/experiments/data_formal \
  --steps 5 --samples-per-gender 1 --workers 3
```

## 限制

- 每条样本一个说话人（30 名 LibriSpeech dev-clean 说话人），语料结论仅覆盖本测试集；
- 单一 seed；AR/扩散采样不保证逐字节复现；
- CAM++/ECAPA/WER 是客观代理，不是 ASV EER 或主观听测；
- 削波控制为独立工程改进，不属于论文算法，仅覆盖 6 条样本 × 2 方法；
- 负面结果、失败记录与偏差均保留在 `report/runs.jsonl`、`analysis/completeness.json`。
