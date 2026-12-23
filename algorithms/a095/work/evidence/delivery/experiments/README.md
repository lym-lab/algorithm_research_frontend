# CPU 小规模真实实验证据（2026-11-20）

本目录归档 `cpu_pilot_20261120` 的真实运行产物，用于证明统一实验框架已跑通，
并为等待 GPU 的正式批量实验提供对照基线。**这不是论文结论**：只有 2 条样本、
1 个种子、CPU 设备。

## 1. 运行配置

- 命令：`python -m a095_experiments.cli all --device cpu --per-gender 1 --steps 30 --seed 1234 --run-id cpu_pilot_20261120`
- 数据：LibriSpeech dev-clean，`ls_m174`（男，3.355 s）、`ls_f84`（女，3.550 s）
- AR 参考：男声样本用 `ar_ref_female.wav`（speaker 1993），女声样本用
  `ar_ref_male.wav`（speaker 1272）；AR 说话人不在评测集
- 方法：Original、Seed-VC Baseline、Global、Token、Smooth-21，各 2 条
- 设备/精度：CPU / float32；torch 2.4.0+cpu；30 扩散步；seed 1234
- 环境：2 vCPU、3.7 GB 内存、无 GPU

## 2. 结果（均值 ± 标准差，n=2）

| 方法 | CAM++↓ | WER↓ | 时长比 | 削波率 %↓ | 峰值 dBFS | 推理秒 | 峰值 RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 1.000 ± 0.000 | 0.045 ± 0.064 | 1.000 ± 0.000 | 0.00 ± 0.00 | -5.57 ± 7.57 | 0.0 | 0 |
| Seed-VC Baseline | 0.258 ± 0.036 | 0.045 ± 0.064 | 0.997 ± 0.001 | 0.05 ± 0.06 | 0.00 ± 0.00 | 220.6 ± 15.0 | 1939 ± 7 |
| Global | 0.186 ± 0.008 | 0.045 ± 0.064 | 1.076 ± 0.024 | 6.15 ± 2.16 | 0.00 ± 0.00 | 281.3 ± 10.0 | 2001 ± 43 |
| Token | 0.237 ± 0.034 | 0.045 ± 0.064 | 1.076 ± 0.024 | 2.36 ± 0.18 | 0.00 ± 0.00 | 282.0 ± 13.8 | 1983 ± 51 |
| Smooth-21 | 0.194 ± 0.033 | 0.045 ± 0.064 | 1.076 ± 0.024 | 5.84 ± 1.73 | 0.00 ± 0.00 | 281.4 ± 12.6 | 1985 ± 53 |

逐条数据见 `pilot/metrics.csv` / `pilot/metrics.json`，聚合见 `pilot/summary.csv`。

## 3. 观察（仅限本 2 条样本）

- CAM++：四种转换方法都显著低于 Original；本批次 Global 平均值最低（0.186），
  Smooth-21 为 0.194，Token 为 0.237，Seed-VC Baseline 为 0.258。样本极少，
  不能据此排序方法优劣。
- WER：所有方法均为 0.045，与 Original 相同。原因是女声样本的参考转写
  `MORREL` 被 Whisper 识别为 `Morel`/`Morrell`，两种输出各产生 1 个替换，
  词级 WER 不变；这暴露了短句 WER 的分辨率限制，正式实验需更多样本。
- 削波：A095 三种预设的 PCM16 输出峰值均为 0 dBFS，Global 削波率约 6.15%、
  Smooth-21 约 5.84%、Token 约 2.36%；Seed-VC Baseline 约 0.05%。输出 RMS 也
  明显高于源语音（-7 ~ -9 dBFS vs -22 ~ -24 dBFS）。这是需要后续关注的
  音量/削波问题，不能仅用 CAM++/WER 评价。
- 时长：A095 三种预设的 AR 随机流相同，输出时长比均为 1.076；Seed-VC
  基线为 0.997。
- 资源：A095 单条约 281 秒、峰值 RSS 约 2.0 GB；基线约 221 秒、1.94 GB；
  均在 3.7 GB CPU 机器上完成，无 OOM。

## 4. 工程问题与修复（真实记录）

- 首轮 Seed-VC 在 30 步推理完成后，因 `pydub` 调用 `ffmpeg` 失败而退出：
  直接以绝对路径运行 venv 解释器时 `.venv/bin` 不在 `PATH`。修复为在批量
  runner 的子进程环境中把 venv `bin` 前置到 `PATH`；重跑成功。
  `pilot/runs.jsonl` 保留了首轮 2 条 `error` 记录（exit code 1 / -15），
  未被删除或改写。
- `prepare-data` 的 CLI 参数位置错误（把 data-dir 当作 parquet）已修复。
- speaker 1673 的前 12 条语音中没有 2–5 秒候选，候选扫描上限从 12 提高到 64；
  选择规则仍为确定性。
- 上述修改不影响官方 A095 算法，也未改论文核心代码。

## 5. 产物

- `pilot/audio/<method>/<sample>.wav`：10 条真实输出音频（PCM16）；
- `pilot/figures/`：2 张波形图、2 张 Mel 频谱图、6 张指标柱状图；
- `pilot/report.md`：自动生成的中文报告（含方法配置与图表）；
- `pilot/run.json`：设备、seed、步数、数据/源码哈希、argv；
- `pilot/meta/`：每次推理的实际配置、输出哈希、耗时；
- `pilot/logs/`：官方流水线日志；`pilot/resources/`：RSS/显存采样；
- `pilot/parent.log`：批量 runner 的进度与指标输出；
- `data-manifest.json` / `samples.csv`：数据来源、哈希与 10 条评测集选择结果；
- `checksums.sha256`：本目录全部文件的 sha256（可用 `sha256sum -c` 复核）。

## 6. 限制

- 只有 2 条样本、1 个种子，不能用于统计显著性结论；
- 无 GPU 实测；GPU 兼容性仅有静态审查，见 `experiments/GPU_COMPATIBILITY.md`；
- 未做主观听测；CAM++/WER 只是客观代理指标；
- 未训练模型、未修改论文算法、未提交 PR。
