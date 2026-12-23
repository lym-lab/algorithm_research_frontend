# A095 削波受控诊断与自适应幅值控制 · clip_study

## 目的与设计

- 控制变量：只关闭 BigVGAN 末端 `clamp(-1, 1)`，其余参数（方法、AR 目标、扩散步数、种子、prompt/style）与正式运行完全一致，重新生成未经截断的 float 波形。
- 官方 clamp 输出不被覆盖；所有改进均是在原始 float 波形后处理，单独标注为自主改进。
- 样本子集：6 条（['ls_m174', 'ls_m251', 'ls_m422', 'ls_f84', 'ls_f1462', 'ls_f1673']），方法：['global', 'smooth21']。子集按清单顺序固定，不依据实验结果挑选。
- 原始 float 运行目录：`/root/research/A095-reproduction/work/experiments/results/formal30_20261121_cpu/clip_study/raw_runs`

## 削波定位

| 方法 | 样本 | 官方 raw peak | 未截断 peak | 未截断 \|x\|>1 % | vocoder pre-clamp peak | CFM mel \|x\|均值 | 目标 mel \|x\|均值 | AR 外部目标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global | ls_m174 | 1 | 1.645 | 4.13 | 1.645 | 2.253 | 5.777 | True |
| global | ls_m251 | 1 | 1.718 | 7.50 | 1.718 | 2.145 | 6.221 | True |
| global | ls_m422 | 1 | 1.733 | 7.54 | 1.733 | 1.928 | 5.614 | True |
| global | ls_f84 | 1 | 1.79 | 6.91 | 1.79 | 2.265 | 5.978 | True |
| global | ls_f1462 | 1 | 1.616 | 8.86 | 1.616 | 2.402 | 6.556 | True |
| global | ls_f1673 | 1 | 1.64 | 7.50 | 1.64 | 2.242 | 5.956 | True |
| smooth21 | ls_m174 | 1 | 1.657 | 4.04 | 1.657 | 2.221 | 5.777 | True |
| smooth21 | ls_m251 | 1 | 1.777 | 7.42 | 1.777 | 2.102 | 6.221 | True |
| smooth21 | ls_m422 | 1 | 1.871 | 7.09 | 1.871 | 1.922 | 5.614 | True |
| smooth21 | ls_f84 | 1 | 1.837 | 6.60 | 1.837 | 2.247 | 5.978 | True |
| smooth21 | ls_f1462 | 1 | 1.613 | 8.98 | 1.613 | 2.366 | 6.556 | True |
| smooth21 | ls_f1673 | 1 | 1.661 | 6.93 | 1.661 | 2.223 | 5.956 | True |

说明：官方输出 raw peak 在 clamp 生效时为 1.0；如果未截断 float 的 peak 已 > 1，则削波发生在声码器内部，而不是 PCM16 导出。vocoder pre-clamp peak 是同一运行中`conv_post` 输出（clamp 之前）的峰值，可与最终波形互相验证。

- CFM 输出 mel 电平与 vocoder pre-clamp peak 的 Pearson r = -0.624；该相关只描述本子集，不作因果推断。
- 基线审计（built-in Seed-VC）也出现 raw peak > 1，说明超范围是 BigVGAN 末端clamp 与固定输出增益的共同结果，并非 Projected CFG 特有。

## 幅值控制对比（样本均值±标准差）

| 方法 | 控制 | 类型 | n | 控制后 \|x\|>1 % | PCM16 ≥0.999 % | WER↓ | 语料 WER↓ | CAM++↓ | ECAPA↓ | LUFS | 增益 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Global | official | official | 6 | n/a | 7.11 | 0.097 ± 0.092 | 0.0991 | 0.278 ± 0.062 | 0.082 ± 0.059 | -6.4 ± 0.5 | 0.00 ± 0.00 |
| Global | raw | diagnostic | 6 | 7.07 | 7.11 | 0.097 ± 0.092 | 0.0991 | 0.278 ± 0.062 | 0.082 ± 0.059 | -6.4 ± 0.5 | 0.00 ± 0.00 |
| Global | clamp_full | diagnostic | 6 | 0.00 | 7.11 | 0.097 ± 0.092 | 0.0991 | 0.278 ± 0.062 | 0.082 ± 0.059 | -6.4 ± 0.5 | 0.00 ± 0.00 |
| Global | peak_norm | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.297 ± 0.058 | 0.086 ± 0.060 | -10.7 ± 0.7 | -4.64 ± 0.34 |
| Global | limiter | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.293 ± 0.061 | 0.079 ± 0.059 | -7.7 ± 0.5 | 0.00 ± 0.00 |
| Global | loudness_match | reference | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.301 ± 0.057 | 0.086 ± 0.061 | -22.3 ± 0.9 | -16.26 ± 1.20 |
| Global | loudness_peak | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.301 ± 0.057 | 0.086 ± 0.061 | -22.3 ± 0.9 | -16.26 ± 1.20 |
| Global | loudness_limiter | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.301 ± 0.057 | 0.086 ± 0.061 | -22.3 ± 0.9 | -16.26 ± 1.20 |
| Smooth-21 (A095) | official | official | 6 | n/a | 6.88 | 0.097 ± 0.092 | 0.0991 | 0.290 ± 0.061 | 0.078 ± 0.052 | -6.5 ± 0.5 | 0.00 ± 0.00 |
| Smooth-21 (A095) | raw | diagnostic | 6 | 6.84 | 6.88 | 0.097 ± 0.092 | 0.0991 | 0.290 ± 0.061 | 0.078 ± 0.052 | -6.5 ± 0.5 | 0.00 ± 0.00 |
| Smooth-21 (A095) | clamp_full | diagnostic | 6 | 0.00 | 6.88 | 0.097 ± 0.092 | 0.0991 | 0.290 ± 0.061 | 0.078 ± 0.052 | -6.5 ± 0.5 | 0.00 ± 0.00 |
| Smooth-21 (A095) | peak_norm | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.305 ± 0.059 | 0.083 ± 0.051 | -11.0 ± 0.8 | -4.86 ± 0.53 |
| Smooth-21 (A095) | limiter | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.302 ± 0.061 | 0.076 ± 0.049 | -7.8 ± 0.5 | 0.00 ± 0.00 |
| Smooth-21 (A095) | loudness_match | reference | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.307 ± 0.058 | 0.084 ± 0.051 | -22.3 ± 0.9 | -16.21 ± 1.24 |
| Smooth-21 (A095) | loudness_peak | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.307 ± 0.058 | 0.084 ± 0.051 | -22.3 ± 0.9 | -16.21 ± 1.24 |
| Smooth-21 (A095) | loudness_limiter | control | 6 | 0.00 | 0.00 | 0.097 ± 0.092 | 0.0991 | 0.307 ± 0.058 | 0.084 ± 0.051 | -22.3 ± 0.9 | -16.21 ± 1.24 |

控制定义：

- `raw`（diagnostic）：不削波、不缩放的原始 float 波形；仅用于定位与对照。
- `clamp_full`（diagnostic）：对拼接后的完整波形做一次性 ±1 硬截断；用于比较逐块 clamp 与整段 clamp。
- `peak_norm`（control）：峰值安全：仅当 |x|max > 0.99 时按 0.99/peak 缩放。
- `limiter`（control）：5 ms 前瞻 / 40 ms 释放的限幅器，阈值 0.99，不改变整体增益。
- `loudness_match`（reference）：整体增益匹配源语音 LUFS，不做峰值保护；用于展示单纯响度匹配的风险。
- `loudness_peak`（control）：自适应增益：匹配源语音 LUFS，并以 0.99 峰值上限约束增益（主候选）。
- `loudness_limiter`（control）：整体增益匹配源语音 LUFS 后，再经限幅器保证不削波。

## 结论与限制

- 是否改进以真实指标为准：削波率降低不等于 WER/相似度不变差；如果某个控制在可懂度或说话人相似度上退化，报告中如实保留。
- `loudness_match` 只匹配源语言响度、不保护峰值，可能出现新的削波，作为反例保留。
- 本子集样本量有限；结论只针对本子集与该 CPU/权重组合，不外推到全部 30 条或 GPU 环境。
- 削波率指标：`|x|>1` 是浮点波形超出满刻度的比例；`PCM16 ≥0.999` 是导出后接近满刻度的比例（含 clamp/导出截断）。

## 图表

![control_metrics_global](figures/control_metrics_global.png)

![control_metrics_smooth21](figures/control_metrics_smooth21.png)

![waveform_compare_smooth21_ls_f1462](figures/waveform_compare_smooth21_ls_f1462.png)

![diagnosis_mel_vs_peak](figures/diagnosis_mel_vs_peak.png)
