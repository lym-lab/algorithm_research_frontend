# A095 创新成果与评分证据表

- 日期：2026-11-27
- run：`formal30_20261121_cpu`
- 说明：仓库与任务描述中未找到正式评分细则；本表按“基础完成度 + 创新加分”
  组织，列出可核验的证据路径，不声称对应具体分值。
- 全部数字来自真实运行产物；负面结果未被删除或改写。

## 1. 基础完成度

| 要求 | 完成内容 | 证据 | 核验方式 |
| --- | --- | --- | --- |
| 官方方法可运行 | 官方 Seed-VC V2 + A095 Projected CFG，公开权重，CPU 30 步；8 个推理方法 + Original | `report/run.json`、`report/runs.jsonl`、`report/metrics.csv` | 查看 `runs.jsonl` 的 270 条成功记录 |
| 平台/服务接入 | FastAPI `/process`、课程平台方法 JSON、真实样例、真实 E2E | `platform/`、`work/evidence/delivery/ar-fix/` | `platform/README.md`、job `f998d8bf7543` |
| 正式实验设计 | 30 条 LibriSpeech、15 男/15 女、30 名说话人、10 条随机目标池、9 方法、同 seed/步数 | `provenance/data-manifest.json`、`provenance/methods_formal.json` | 对照 `manifest.json` 与 `methods_formal.json` |
| 指标完整 | CAM++、ECAPA、Whisper WER、语料 WER、时长、LUFS、PCM16 削波、声码器前峰值、推理时间、RSS | `report/metrics.csv`、`report/summary.csv` | 打开 CSV 列名与逐样本行 |
| 统计严谨 | 均值/标准差、95% CI、配对差、p、Cohen's dz、语料 WER bootstrap、逐样本 CSV | `analysis/method_stats.csv`、`analysis/paired_vs_seedvc.csv`、`analysis/paired_samples_vs_seedvc.csv` | 与报告表 3.1/3.2 对照 |
| 完整性 | 270/270 对成功；20/20 检查 PASS；重复/缺失/未解决失败均为 0 | `analysis/completeness.json` | `overall=pass`、`checks_failed=[]` |
| 可复现文档 | 实验 README、CLI/API 接口、CPU/GPU 兼容性、复现说明、24 项单元测试 | `experiments/README.md`、`experiments/INTERFACE.md`、`experiments/GPU_COMPATIBILITY.md`、`REPRODUCTION.md`、`experiments/tests/` | `unittest discover -s tests` 24/24 |
| 结果呈现 | 正式报告、方法指标图、2×2 消融图、削波诊断图、30 条波形/频谱 | `report/report.md`、`report/figures/`、`analysis/figures/` | 打开 PNG 与报告引用 |
| 平台契约 | 方法 JSON 校验、默认值、真实 multipart 适配 6/6；构建成功 | `work/evidence/delivery/platform-tests/` | `npm test`、`npm run build` 日志 |
| 证据包 | 203 个文件、85,603,118 字节、逐文件 sha256 | `work/evidence/formal30_20261121_cpu/` | `sha256sum -c checksums.sha256` |

## 2. 创新加分

| 创新点 | 做法 | 结果（含负面） | 证据 |
| --- | --- | --- | --- |
| Seed-VC 内置匿名基线因果审计 | 12 项不变量、5 步短跑、逐字节输出对比，证明基线忽略外部 AR 目标/cfg2/投影 | 12/12 PASS；正式实验 30 步 | `audit/baseline_audit.json`、`audit/baseline_audit.md` |
| 两阶段 2×2 消融 | 固定 scale2=3.0，分离“随机目标 RT”与“投影项”，显式定义 scale1=0 的等价关闭 | RT 主效应不显著；投影项使 CAM++ 升高（No-RT +0.015、RT +0.011，p<0.01），无隐私收益 | `analysis/ablation_cells.csv`、`analysis/ablation_contrasts.csv`、`analysis/figures/ablation_2x2.png` |
| 双说话人模型交叉验证 | CAM++ 与 ECAPA 同时评测，报告总体/方法内/排序/方向一致性 | 逐句 r≈0.10；7 个非基线方法方向全部不一致；隐私结论仅 CAM++ 支持 | `analysis/model_agreement.csv`、`analysis/model_agreement_directions.csv` |
| 削波根因与受控治理 | 定位 BigVGAN 内部 clamp；关闭 clamp 重生成 float；7 种幅值控制；raw float 统计 | 240/240 条 clamp 前峰值 >1；PCM16 削波 6.19–8.47%；控制可降到 0%、WER 不变，但 CAM++ 略升（+0.011 至 +0.022） | `clip_study/clip_study.md`、`clip_study/clip_diagnosis.csv`、`clip_study/figures/` |
| 统计与可审计性 | 配对 t 检验、dz、语料 WER bootstrap、逐样本 CSV、203 文件证据包、校验和 | 270 对全核验；20/20 完整性；音频/raw/meta/log/图齐全 | `analysis/`、`report/`、`checksums.sha256`、`evidence-manifest.json` |
| 诚实的负面结果 | 基线因果审计、消融、双模型不一致、削波无收益全部保留 | 报告第 3–5 节与 README 明确写出 | `PERSONAL_MODULE_REPORT.md`、`report/report.md`、`analysis/analysis.md` |
| 工程可复现 | CPU 适配（HuBERT float32、BigVGAN 诊断开关）、可断点续跑 runner、24 项测试、平台同步服务与队列/取消 | 单条 178–240 s，峰值约 2.9 GB；服务 4 秒约 6 分钟 | `experiments/`、`platform/`、`work/evidence/delivery/behavior/` |

## 3. 答辩展示建议

1. 先看 `PROJECT.md` 的结论摘要与“准确表述”；
2. 打开 `report/report.md` 的方法表、配对差异表、2×2 消融表、削波表；
3. 展示 `analysis/figures/ablation_2x2.png` 与 `clip_study/figures/`；
4. 用 `analysis/completeness.json` 与 `audit/baseline_audit.json` 证明完整性/因果审计；
5. 最后说明 `analysis/model_agreement_directions.csv` 的方向不一致与负面结果。

## 4. 非声明

- 不声称复现论文全部数值；
- 不声称 A095 已取得稳健的隐私提升；
- 不声称 ECAPA 无差异等于无隐私差异；
- 不把削波控制或 2×2 消融说成论文官方组件；
- 不把样例单条 CAM++ 当作总体结论；
- 不把 CPU 工程优化当作算法创新。