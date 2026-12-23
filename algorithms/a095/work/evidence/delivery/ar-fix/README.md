# AR 参考音频修复与真实 E2E 复验（2026-11-20）

## 1. 问题与根因

交付审计发现 `platform/service/assets/ar_reference_female_4s.wav` 的字节内容与
`work/inputs/source_male_4s.wav` 完全相同（sha256 `01a856…`），而不是离线复现和前端样例
实际使用的女性参考 `work/inputs/ar_target_female_4s.wav`（sha256 `b319…`）。
服务 job `95b80a8baf39` 确实使用了这个错误资产作为 AR context。

## 2. 修复动作

1. 备份原资产到 `asset-before.wav`（sha256 `01a856…`，与男性演示源相同）。
2. 用 `work/inputs/ar_target_female_4s.wav` 覆盖
   `platform/service/assets/ar_reference_female_4s.wav`（sha256 `b319…`）。
3. 重启 FastAPI 服务，确认 `/healthz` 正常。
4. 用平台自身的 `runAlgorithm()` 代码对同一 4 秒男声输入重跑真实端到端
   （`smooth21`、30 步），输出归档于本目录。

推理日志 `inference.log` 第 6 行确认本次使用
`.../platform/service/assets/ar_reference_female_4s.wav`，且该文件当前 sha256 为 `b319…`
（`asset-after.wav`）。

## 3. 新任务结果（job `f998d8bf7543`）

| 项目 | 实测值 |
| --- | --- |
| 状态 | succeeded |
| 前端总耗时 | 340.07 s |
| 推理耗时 | 332.38 s |
| 指标耗时 | 5.19 s |
| CAM++ 源-输出余弦 | 0.324211 |
| 输出 | 22050 Hz、5.074 s、223788 B |
| 输出 sha256 | `f3ef025ecd7ec878cba5ee94a87bb9ba6502cd9f4996ae0580147fbfada7acc0` |
| 输出峰值 | 0.0 dBFS；|x| ≥ 0.999 的样本占 7.04% |

指标原文见 `metrics.json`，任务记录见 `job.json`，推理日志见 `inference.log`，
前端控制台记录见 `e2e-console.txt`。

## 4. 与历史结果的关系

| 运行 | AR 资产 | 输出时长 | CAM++ | 说明 |
| --- | --- | --- | --- | --- |
| 离线复现 `run_smooth21_4s_v2` | 女性参考 `b319…` | 6.56 s | 0.275995 | 官方 run.sh 离线真实推理 |
| 旧服务 job `95b80a8baf39` | 错误（男性源 `01a856…`） | 4.667 s | 0.276114 | AR 资产错误，不能作为正式证据 |
| 新服务 job `f998d8bf7543` | 女性参考 `b319…` | 5.074 s | 0.324211 | 本目录；修复后的真实 E2E |

AR 采样与扩散采样均未固定随机种子，因此同一输入的同配置运行不会逐字节复现
（离线 6.56 s 与本次 5.07 s 都是真实结果）。本次修复验证的是“服务实际使用正确资产”
这一事实，而不是对历史输出的逐样本复刻。

## 5. 观察

离线样例输出（6.56 s）与本次服务输出的峰值均为 0.0 dBFS，按 |x| ≥ 0.999 统计的削波样本
分别占 4.54% 和 7.04%。这属于当前官方管线的真实输出特性；基础实验阶段会统一统计削波率，
不在本阶段修改论文核心算法。
