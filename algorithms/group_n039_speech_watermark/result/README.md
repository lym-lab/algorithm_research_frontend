# 实验结果目录说明

`result/` 保存项目运行产生的结果、统计文件和可视化图表。批量实验目录只保存表格、JSON 和图片，不保存 WAV、MP3 等音频文件；批量计算所需的临时音频会放在系统临时目录中，并在运行结束后删除。

## 主要目录

| 目录 | 内容 |
|---|---|
| `batch_results/` | Logistic 映射的 150 组正式批量实验 |
| `batch_results_tent/` | Tent Map 的 150 组批量实验 |
| `batch_results_sine/` | Sine Map 的 150 组批量实验 |
| `batch_results_random/` | 固定种子随机选帧的 150 组批量实验 |
| `mapping_comparison/` | 四种选帧方法的综合对比图和汇总表 |
| `results_sp01_improved/` | `sp01 + Chorus` 单个例子的完整结果，包含音频和各攻击子目录 |
| `results_sp01_odg/` | 单个例子的 ODG 验证结果 |

## 批量结果文件

每个 `batch_results*` 目录通常包含：

- `results.csv`：适合用 Excel 或表格软件查看的逐组结果。
- `results.json`：包含实验组数、各指标平均值和每一组的详细结果。
- `plots/ncc_by_attack.png`：各攻击下的 NCC 图。
- `plots/odg_by_attack.png`：各攻击下的 ODG 图。
- `plots/pesq_by_attack.png`：各攻击下的 PESQ 图。
- `plots/snr_ncc_scatter.png`：载体 SNR 与恢复 NCC 的散点图。
- `plots/summary.md`：该批量实验的指标摘要。

NCC 越接近 1，水印恢复越好；ODG 越接近 0，载体音频的感知差异越小；PESQ 越高，恢复语音质量越好；SNR 越高，嵌入水印对载体音频的影响越小。

## 综合对比结果

`mapping_comparison/` 中的 `mapping_metrics_comparison.png` 同时对比 Logistic、Tent、Sine 和固定种子随机选帧的 NCC、ODG、PESQ 与载体 SNR；`summary.md` 保存对应的平均值。

## 单个例子目录

单个例子目录用于试听和检查流程，结构如下：

```text
results_sp01_improved/
├── original/
│   ├── secret.wav
│   └── cover.wav
├── NoAttack/
├── AS/
├── AWGN/
├── LPF/
├── RQ/
├── RS/
└── MP3/
```

每种攻击目录中可包含攻击后的载体音频、恢复后的秘密音频和 `metrics.json`。`key.npz` 保存提取水印所需的实验密钥参数，不应在不同实验之间混用。

## 推荐查看顺序

1. 查看 `batch_results/results.json` 了解 Logistic 基线结果。
2. 查看其他三个 `batch_results_*` 目录，比较不同选帧方法。
3. 打开 `mapping_comparison/mapping_metrics_comparison.png` 查看综合柱状图。
4. 需要试听时查看 `results_sp01_improved/` 下的单个例子音频。
