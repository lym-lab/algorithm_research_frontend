# A095 基础实验报告 · cpu_pilot_20261120

- 生成时间：2026-11-20T09:11:31+00:00
- 设备请求：`cpu`；实际：`cpu`
- 扩散步数：30；随机种子：1234
- 样本：ls_m174, ls_f84
- 方法：original, seedvc, global, token, smooth21
- 数据清单 sha256：`6679af16fed689c83aba95a436370b168cf82ba30a6e65246025d091fa62b2a3`
- **本报告是小规模验证（样本少于 10 条），不能替代 GPU 正式批量实验。**

## 方法

| 方法 | target | AR target | convert_style | 投影 | scale1 | scale2 | steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original (`original`) | `source` | `ar_ref` | False | global | 0.0 | 0.0 | 30 |
| Seed-VC Baseline (`seedvc`) | `ar_ref` | `ar_ref` | False | global | 0.0 | 0.7 | 30 |
| Global (`global`) | `source` | `ar_ref` | True | global | 1.2 | 2.9 | 30 |
| Token (`token`) | `source` | `ar_ref` | True | token | 0.1 | 1.3 | 30 |
| Smooth-21 (`smooth21`) | `source` | `ar_ref` | True | smooth | 1.1 | 2.8 | 30 |

注：Original 为文件复制，不执行推理；Seed-VC Baseline 使用普通 VC 分支，其 AR target 与投影列不参与计算。

## 指标汇总（样本均值±标准差）

| 方法 | n | CAM++↓ | Whisper WER↓ | 时长比 | 削波率 %↓ | 峰值 dBFS | 推理秒 | 峰值 RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 2 | 1.000 ± 0.000 | 0.045 ± 0.064 | 1.000 ± 0.000 | 0.00 ± 0.00 | -5.57 ± 7.57 | 0.0 ± 0.0 | 0 ± 0 |
| Seed-VC Baseline | 2 | 0.258 ± 0.036 | 0.045 ± 0.064 | 0.997 ± 0.001 | 0.05 ± 0.06 | 0.00 ± 0.00 | 220.6 ± 15.0 | 1939 ± 7 |
| Global | 2 | 0.186 ± 0.008 | 0.045 ± 0.064 | 1.076 ± 0.024 | 6.15 ± 2.16 | 0.00 ± 0.00 | 281.3 ± 10.0 | 2001 ± 43 |
| Token | 2 | 0.237 ± 0.034 | 0.045 ± 0.064 | 1.076 ± 0.024 | 2.36 ± 0.18 | 0.00 ± 0.00 | 282.0 ± 13.8 | 1983 ± 51 |
| Smooth-21 | 2 | 0.194 ± 0.033 | 0.045 ± 0.064 | 1.076 ± 0.024 | 5.84 ± 1.73 | 0.00 ± 0.00 | 281.4 ± 12.6 | 1985 ± 53 |

## 指标定义

- CAM++：源语音与输出语音的说话人嵌入余弦相似度；自比为 1.0，越低越不相似。
- Whisper WER：输出经 whisper-small.en 贪心转写后，相对 LibriSpeech 转写的词错误率；文本统一小写并去除标点。
- 时长比：输出时长 / 输入时长；AR 采样会导致时长变化。
- 削波率：解码后 |x| ≥ 0.999 的样本比例；峰值 dBFS 同时记录在 metrics.csv。
- 推理秒：子进程内模型加载+推理+写盘；峰值 RSS 由 0.5 秒采样的进程组内存得到。
- Original 不推理，推理秒/RSS 记为 0。

## 图表

![waveforms_ls_m174](figures/waveforms_ls_m174.png)

![waveforms_ls_f84](figures/waveforms_ls_f84.png)

![spectrograms_ls_m174](figures/spectrograms_ls_m174.png)

![spectrograms_ls_f84](figures/spectrograms_ls_f84.png)

![metric_cam_similarity](figures/metric_cam_similarity.png)

![metric_wer](figures/metric_wer.png)

![metric_duration_ratio](figures/metric_duration_ratio.png)

![metric_clipped_ratio](figures/metric_clipped_ratio.png)

![metric_inference_seconds](figures/metric_inference_seconds.png)

![metric_peak_rss_mb](figures/metric_peak_rss_mb.png)

## 数据与限制

- 本报告实际使用 2 条评测样本（ls_m174, ls_f84）；完整协议为 5 男 5 女共 10 条，AR 参考来自未参与评测的男女说话人，按相反性别配对。
- 已设置 random/numpy/torch 种子；AR 与扩散采样仍可能受平台、torch 版本和并行方式影响，正式实验应多种子重复并报告均值±标准差。
- Whisper WER 只反映可懂度，不等同主观匿名性；CAM++ 也只是客观相似度。
- 本报告为 CPU 小规模验证；正式结论需等待 GPU 批量实验。
