# A095 正式实验报告 · formal30_20261121_cpu

- 生成时间：2026-11-21T12:06:47+00:00
- 设备请求：`cpu`；实际：`cpu`
- 扩散步数：30；随机种子：1234
- 样本数：30；样本：ls_m174, ls_m251, ls_m422, ls_m652, ls_m777, ls_m1272, ls_m2078, ls_m2086, ls_m2428, ls_m2803, ls_m2902, ls_m3000, ls_m3170, ls_m3752, ls_m5536, ls_f84, ls_f1462, ls_f1673, ls_f1919, ls_f1988, ls_f1993, ls_f2035, ls_f2277, ls_f2412, ls_f3081, ls_f3536, ls_f3576, ls_f3853, ls_f5338, ls_f5895
- 方法：original, seedvc, global, token, smooth21, rt_smooth21_fixed, rt_only, nort_cfg, nort_smooth21
- 数据清单 sha256：`cad693aefc8069154ef352b04e88467fc8c0264a63a8372fa307393fd7bf4e4d`
- 方法配置 sha256：`ab324a0bb7c8ebf3c634b94a42a40800b5e6117e0c255fb41f62a341e9cea401`

## 方法

| 方法 | target | AR target | convert_style | anon_only | stage2_zero | 投影 | scale1 | scale2 | steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed-VC Baseline (`seedvc`) | `source` | `none` | True | True | 官方耦合 | smooth | 0.7 | 0.7 | 30 |
| Global (`global`) | `source` | `random_pool` | True | False | 官方耦合 | global | 1.2 | 2.9 | 30 |
| Token (`token`) | `source` | `random_pool` | True | False | 官方耦合 | token | 0.1 | 1.3 | 30 |
| Smooth-21 (A095) (`smooth21`) | `source` | `random_pool` | True | False | 官方耦合 | smooth | 1.1 | 2.8 | 30 |
| Ablation: RT + Projected CFG (`rt_smooth21_fixed`) | `source` | `random_pool` | True | False | 官方耦合 | smooth | 1.0 | 3.0 | 30 |
| Ablation: RT only (`rt_only`) | `source` | `random_pool` | True | False | 官方耦合 | smooth | 0.0 | 3.0 | 30 |
| Ablation: No-RT + CFG (`nort_cfg`) | `source` | `none` | True | True | False | smooth | 0.0 | 3.0 | 30 |
| Ablation: No-RT + Projected CFG (`nort_smooth21`) | `source` | `none` | True | True | False | smooth | 1.0 | 3.0 | 30 |
| Original (`original`) | `source` | `ar_ref` | True | False | 官方耦合 | smooth | 1.1 | 2.8 | 30 |

注：Original 为文件复制，不执行推理；Seed-VC Baseline 使用内置匿名分支（AR 无外部目标、CFM prompt/style 置零），其 AR target / 投影列不参与计算。`stage2_zero=官方耦合` 表示 CFM prompt/style 置零与 `anonymization_only` 保持一致；消融中的 `false` 表示 AR 仍不用外部目标、但第二阶段改用源 prompt/style，仅通过注入点差异实现 2×2 对照。

## 指标汇总（样本均值±标准差）

| 方法 | n | CAM++↓ | ECAPA↓ | WER 均值↓ | 语料 WER↓ | 时长比 | PCM16 削波 %↓ | clamp 前峰值 | LUFS | 推理秒 | 峰值 RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed-VC Baseline | 30 | 0.309 ± 0.085 | 0.072 ± 0.098 | 0.062 ± 0.066 | 0.060 | 1.015 ± 0.035 | 0.15 ± 0.20 | 1.18 ± 0.11 | -12.9 ± 1.2 | 178.1 ± 15.9 | 2919 ± 51 |
| Global | 30 | 0.252 ± 0.088 | 0.074 ± 0.087 | 0.078 ± 0.077 | 0.072 | 1.018 ± 0.033 | 6.38 ± 1.58 | 1.67 ± 0.09 | -6.6 ± 0.4 | 205.7 ± 17.6 | 2921 ± 33 |
| Token | 30 | 0.305 ± 0.076 | 0.076 ± 0.099 | 0.072 ± 0.077 | 0.067 | 1.018 ± 0.033 | 1.22 ± 0.54 | 1.43 ± 0.10 | -9.5 ± 0.7 | 213.8 ± 20.1 | 2927 ± 42 |
| Smooth-21 (A095) | 30 | 0.265 ± 0.085 | 0.075 ± 0.089 | 0.083 ± 0.080 | 0.077 | 1.018 ± 0.033 | 6.19 ± 1.54 | 1.70 ± 0.11 | -6.6 ± 0.4 | 211.4 ± 15.5 | 2917 ± 43 |
| Ablation: RT + Projected CFG | 30 | 0.257 ± 0.087 | 0.074 ± 0.091 | 0.078 ± 0.077 | 0.072 | 1.018 ± 0.033 | 7.03 ± 1.61 | 1.73 ± 0.08 | -6.4 ± 0.4 | 225.3 ± 25.0 | 2925 ± 50 |
| Ablation: RT only | 30 | 0.245 ± 0.092 | 0.072 ± 0.087 | 0.075 ± 0.075 | 0.069 | 1.018 ± 0.033 | 7.87 ± 1.60 | 1.79 ± 0.10 | -6.2 ± 0.4 | 234.7 ± 22.3 | 2918 ± 37 |
| Ablation: No-RT + CFG | 30 | 0.247 ± 0.087 | 0.074 ± 0.092 | 0.067 ± 0.074 | 0.060 | 1.015 ± 0.035 | 8.47 ± 1.84 | 1.78 ± 0.09 | -6.1 ± 0.4 | 238.8 ± 13.5 | 2943 ± 58 |
| Ablation: No-RT + Projected CFG | 30 | 0.263 ± 0.084 | 0.076 ± 0.093 | 0.069 ± 0.078 | 0.062 | 1.015 ± 0.035 | 7.51 ± 1.77 | 1.75 ± 0.10 | -6.3 ± 0.4 | 239.6 ± 19.8 | 2936 ± 52 |
| Original | 30 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.028 ± 0.036 | 0.026 | 1.000 ± 0.000 | 0.00 ± 0.00 | n/a | -25.0 ± 4.8 | 0.0 ± 0.0 | 0 ± 0 |

## 阶段行为审计

| 方法 | 外部 AR 目标调用数 | 使用外部 AR 目标的样本数 | CFM 零条件样本数 | raw |x|>1 样本数 |
| --- | --- | --- | --- | --- |
| Seed-VC Baseline | 0 | 0 | 30 | 0 |
| Global | 30 | 30 | 0 | 0 |
| Token | 30 | 30 | 0 | 0 |
| Smooth-21 (A095) | 30 | 30 | 0 | 0 |
| Ablation: RT + Projected CFG | 30 | 30 | 0 | 0 |
| Ablation: RT only | 30 | 30 | 0 | 0 |
| Ablation: No-RT + CFG | 0 | 0 | 0 | 0 |
| Ablation: No-RT + Projected CFG | 0 | 0 | 0 | 0 |
| Original | 0 | 0 | 0 | 0 |

## 基线因果审计（Seed-VC 内置匿名）

- 审计文件：`/root/research/A095-reproduction/work/experiments/audit/baseline_20261121T124502Z/baseline_audit.json`
- 样本：ls_m174, ls_f84；步数：5；种子：1234
- 不变量检查：12/12 通过。
- 结论：内置匿名分支的 AR 第一阶段接收空外部目标（`target_tokens=0`）；更换外部 AR 目标、cfg2 或投影模式均产生逐字节相同的输出，说明该基线只使用 cfg1 且不经过 Projected CFG。改变 cfg1、prompt/style 条件、CFM 目标或关闭 convert_style 才会改变输出。

| 检查 | 通过 | 细节 |
| --- | --- | --- |
| ls_f84: ignored inputs leave raw waveform unchanged | True | identical to base: ['9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813']; expected ['ar_target_a', 'ar_target_b', 'cfg2_high', 'projection_token'] |
| ls_f84: AR receives an empty external target | True | all recorded AR calls have target_tokens=0 |
| ls_f84: external AR target does not change CFM prompt length | True | prompt_frames=[604] |
| ls_f84: source-condition override changes output | True | stage2_zero_condition=False must differ from base |
| ls_f84: CFM target identity changes output | True | target=pool must differ from target=source |
| ls_m174: ignored inputs leave raw waveform unchanged | True | identical to base: ['fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9']; expected ['ar_target_a', 'ar_target_b', 'cfg2_high', 'projection_token'] |
| ls_m174: AR receives an empty external target | True | all recorded AR calls have target_tokens=0 |
| ls_m174: external AR target does not change CFM prompt length | True | prompt_frames=[605] |
| ls_m174: source-condition override changes output | True | stage2_zero_condition=False must differ from base |
| ls_m174: CFM target identity changes output | True | target=pool must differ from target=source |
| ls_m174: cfg1 changes output | True | cfg1=0.2 and 1.2 must both differ from 0.7 |
| ls_m174: non-convert_style bypasses AR | True | ar_generate_calls=0 |

## 削波与响度观察

- 有诊断数据的样本：240 条；声码器 clamp 前峰值 >1 的样本 240 条（100.0%），clamp 前峰值最大 1.969。
- 官方保存的 raw 波形仍经过 BigVGAN 内部 clamp，因此 raw peak 为 1.0、`|x|>1` 比例为 0；这不代表声码器输出未超范围，真实超范围比例需关闭 clamp 后测量。
- 输出相对源语音的 LUFS 差值：均值 +17.39 dB，范围 +0.15 至 +35.99 dB。
- 受控重生成（关闭 clamp、保存 float 波形、7 种幅值控制）见 `figures/clipping_diagnosis.png` 与 `clip_study/clip_study.md`（若已运行）。幅值控制是独立工程改进，不替代官方方法结果。

## 两阶段消融设计（2×2 + 完整方法）

| | 投影项关闭（scale1=0） | 投影项开启（scale1=1.0） |
| --- | --- | --- |
| No-RT（AR 无外部目标） | `nort_cfg`：0 / 3.0 | `nort_smooth21`：1.0 / 3.0 |
| RT（AR 使用随机目标） | `rt_only`：0 / 3.0 | `rt_smooth21_fixed`：1.0 / 3.0 |

2×2 两组均使用 `smooth` 投影、kernel 21，并固定 s2=3.0；切换的是 scale1：0 时投影项权重为 0（等价于关闭），1.0 时投影项生效。`smooth21`（1.1/2.8）是论文最终调优系数下的完整 A095，不属于 2×2 单元，仅作参考。No-RT 单元通过实验开关只关闭外部 AR 上下文，同时保留源 prompt/style，以便与 RT 单元比较。

## 指标定义

- CAM++：源语音与输出语音的说话人嵌入余弦相似度；自比为 1.0，越低越不相似。
- ECAPA：SpeechBrain ECAPA-VoxCeleb（VoxCeleb 预训练，独立于 CAM++）的同一余弦指标。
- Whisper WER：输出经 whisper-small.en 贪心转写后，相对 LibriSpeech 转写的词错误率；文本统一小写并去除标点。WER 均值为逐句 WER 的算术平均，语料 WER 为总错误词数/总参考词数。
- 时长比：输出时长 / 输入时长；AR 采样会导致时长变化。
- PCM16 削波率：解码后 |x| ≥ 0.999 的样本比例；raw>1 % 为导出前 float32 波形中 |x|>1 的比例，用于区分声码器内部削波与 PCM16 导出/量化。
- LUFS：pyloudnorm 积分响度（ITU-R BS.1770）；源语音响度并记录在 metrics.csv。
- 推理秒：子进程内模型加载+推理+写盘；峰值 RSS 由 0.5 秒采样的进程组内存得到。
- Original 不推理，推理秒/RSS 记为 0。

## 图表

![ablation_2x2](figures/ablation_2x2.png)

![clipping_diagnosis](figures/clipping_diagnosis.png)

![waveforms_ls_m174](figures/waveforms_ls_m174.png)

![waveforms_ls_m251](figures/waveforms_ls_m251.png)

![waveforms_ls_m422](figures/waveforms_ls_m422.png)

![waveforms_ls_m652](figures/waveforms_ls_m652.png)

![waveforms_ls_m777](figures/waveforms_ls_m777.png)

![waveforms_ls_m1272](figures/waveforms_ls_m1272.png)

![waveforms_ls_m2078](figures/waveforms_ls_m2078.png)

![waveforms_ls_m2086](figures/waveforms_ls_m2086.png)

![waveforms_ls_m2428](figures/waveforms_ls_m2428.png)

![waveforms_ls_m2803](figures/waveforms_ls_m2803.png)

![waveforms_ls_m2902](figures/waveforms_ls_m2902.png)

![waveforms_ls_m3000](figures/waveforms_ls_m3000.png)

![waveforms_ls_m3170](figures/waveforms_ls_m3170.png)

![waveforms_ls_m3752](figures/waveforms_ls_m3752.png)

![waveforms_ls_m5536](figures/waveforms_ls_m5536.png)

![waveforms_ls_f84](figures/waveforms_ls_f84.png)

![waveforms_ls_f1462](figures/waveforms_ls_f1462.png)

![waveforms_ls_f1673](figures/waveforms_ls_f1673.png)

![waveforms_ls_f1919](figures/waveforms_ls_f1919.png)

![waveforms_ls_f1988](figures/waveforms_ls_f1988.png)

![waveforms_ls_f1993](figures/waveforms_ls_f1993.png)

![waveforms_ls_f2035](figures/waveforms_ls_f2035.png)

![waveforms_ls_f2277](figures/waveforms_ls_f2277.png)

![waveforms_ls_f2412](figures/waveforms_ls_f2412.png)

![waveforms_ls_f3081](figures/waveforms_ls_f3081.png)

![waveforms_ls_f3536](figures/waveforms_ls_f3536.png)

![waveforms_ls_f3576](figures/waveforms_ls_f3576.png)

![waveforms_ls_f3853](figures/waveforms_ls_f3853.png)

![waveforms_ls_f5338](figures/waveforms_ls_f5338.png)

![waveforms_ls_f5895](figures/waveforms_ls_f5895.png)

![spectrograms_ls_m174](figures/spectrograms_ls_m174.png)

![spectrograms_ls_m251](figures/spectrograms_ls_m251.png)

![spectrograms_ls_m422](figures/spectrograms_ls_m422.png)

![spectrograms_ls_m652](figures/spectrograms_ls_m652.png)

![spectrograms_ls_m777](figures/spectrograms_ls_m777.png)

![spectrograms_ls_m1272](figures/spectrograms_ls_m1272.png)

![spectrograms_ls_m2078](figures/spectrograms_ls_m2078.png)

![spectrograms_ls_m2086](figures/spectrograms_ls_m2086.png)

![spectrograms_ls_m2428](figures/spectrograms_ls_m2428.png)

![spectrograms_ls_m2803](figures/spectrograms_ls_m2803.png)

![spectrograms_ls_m2902](figures/spectrograms_ls_m2902.png)

![spectrograms_ls_m3000](figures/spectrograms_ls_m3000.png)

![spectrograms_ls_m3170](figures/spectrograms_ls_m3170.png)

![spectrograms_ls_m3752](figures/spectrograms_ls_m3752.png)

![spectrograms_ls_m5536](figures/spectrograms_ls_m5536.png)

![spectrograms_ls_f84](figures/spectrograms_ls_f84.png)

![spectrograms_ls_f1462](figures/spectrograms_ls_f1462.png)

![spectrograms_ls_f1673](figures/spectrograms_ls_f1673.png)

![spectrograms_ls_f1919](figures/spectrograms_ls_f1919.png)

![spectrograms_ls_f1988](figures/spectrograms_ls_f1988.png)

![spectrograms_ls_f1993](figures/spectrograms_ls_f1993.png)

![spectrograms_ls_f2035](figures/spectrograms_ls_f2035.png)

![spectrograms_ls_f2277](figures/spectrograms_ls_f2277.png)

![spectrograms_ls_f2412](figures/spectrograms_ls_f2412.png)

![spectrograms_ls_f3081](figures/spectrograms_ls_f3081.png)

![spectrograms_ls_f3536](figures/spectrograms_ls_f3536.png)

![spectrograms_ls_f3576](figures/spectrograms_ls_f3576.png)

![spectrograms_ls_f3853](figures/spectrograms_ls_f3853.png)

![spectrograms_ls_f5338](figures/spectrograms_ls_f5338.png)

![spectrograms_ls_f5895](figures/spectrograms_ls_f5895.png)

![metric_cam_similarity](figures/metric_cam_similarity.png)

![metric_ecapa_similarity](figures/metric_ecapa_similarity.png)

![metric_wer](figures/metric_wer.png)

![metric_corpus_wer](figures/metric_corpus_wer.png)

![metric_duration_ratio](figures/metric_duration_ratio.png)

![metric_clipped_ratio](figures/metric_clipped_ratio.png)

![metric_vocoder_preclamp_peak_max](figures/metric_vocoder_preclamp_peak_max.png)

![metric_cfm_output_mel_abs_mean](figures/metric_cfm_output_mel_abs_mean.png)

![metric_output_lufs](figures/metric_output_lufs.png)

![metric_inference_seconds](figures/metric_inference_seconds.png)

![metric_peak_rss_mb](figures/metric_peak_rss_mb.png)

## 数据与限制

- 本报告实际使用 30 条评测样本；正式协议为 15 男 15 女共 30 条 dev-clean 完整句（5–10 秒），30 名不同说话人，随机 AR 目标来自未参与评测的 10 名说话人池（5 男 5 女，每人 3–6 秒）。
- 已设置 random/numpy/torch 种子；AR 与扩散采样仍可能受平台、torch 版本和并行方式影响，正式结论应多种子重复并报告均值±标准差。
- Whisper WER 只反映可懂度，不等同主观匿名性；CAM++/ECAPA 也只是客观相似度。EER 需要独立的 ASV 试验协议，本报告不将余弦相似度等同于 EER。
- 本报告为 CPU 批量实验；推理时间与内存不代表 GPU 性能。
