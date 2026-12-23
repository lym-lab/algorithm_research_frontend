# A095 实验图表副本

本目录图片均从算法仓库封存证据逐字节复制，未改写像素或文字；用于根目录 README §7 的案例可视化。

| 文件 | 内容 | 封存证据来源 | SHA-256 |
| --- | --- | --- | --- |
| `method_ci.png` | 9 方法 CAM++ / ECAPA / WER / 削波率（均值与 95% CI） | `algorithms/a095/work/evidence/formal30_20261121_cpu/analysis/figures/method_ci.png` | `b219b861089825de1df16a51fa23a809ce6c04d923ee1fc6154b07d8f33446ad` |
| `paired_deltas_vs_seedvc.png` | 相对 Seed-VC Baseline 的配对差异 | `algorithms/a095/work/evidence/formal30_20261121_cpu/analysis/figures/paired_deltas_vs_seedvc.png` | `4f5c046ad4e7167c9d2b02d1b50bf9f2713172f91750e6a3c3f0cebd4f7f828b` |
| `model_agreement.png` | CAM++ 与 ECAPA 一致性 | `algorithms/a095/work/evidence/formal30_20261121_cpu/analysis/figures/model_agreement.png` | `c856fee5464e7afa489d1eaf0160d663926b5ed2ffdd81c05c51489b4b0fce67` |
| `clip_controls.png` | 7 种幅值控制下的削波与指标 | `algorithms/a095/work/evidence/formal30_20261121_cpu/analysis/figures/clip_controls.png` | `233a157851ec6bc5d2731a41e76dc944db29d73fde6db8f55d7abe2f15b8a601` |
| `ablation_2x2.png` | 2×2 消融（随机目标 × 投影项） | `algorithms/a095/work/evidence/formal30_20261121_cpu/report/figures/ablation_2x2.png` | `3c6f3a5193f6edf4f573b3afb6d2d76d1e2792011aaf9381e45b778c87099ef2` |
| `clipping_diagnosis.png` | 声码器前峰值与 PCM16 削波诊断 | `algorithms/a095/work/evidence/formal30_20261121_cpu/report/figures/clipping_diagnosis.png` | `dee00aebf314a27da606f07f81b1ead0526fe6818a9aa482c1bd122ca5d45875` |

校验命令（在本目录执行）：

```bash
sha256sum *.png
```
