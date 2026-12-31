# 结果快照

`results/a48_exact/` 是 B 端最终结果的选定快照，包含：

- `REPORT.md`、`CLASSIFICATION.md`、`SECURITY.md`、`BUDGET.md`；
- 验证集/测试集汇总表、逐种子/逐录音表、攻击汇总表；
- `B_rows.csv`、条件热力图、计时和功能往返；
- `test/summary.csv`、`test/by_seed.csv`、`test/frozen.json`；
- `budget/summary.csv`、`mos/quality.csv`（仅客观质量指标，不是真人 MOS）；
- 元数据、覆盖核验和运行环境记录。

没有包含：

- 每个种子的 `.pt` 权重和 `runs/`；
- `data/cache`、原始音频、A 的 A48 交接包；
- `test/` 下的逐种子大 JSON、`replay/`、`robustness/`、`extended/` 大目录；
- 完整 `N038_B_exact_results.zip`。

这些大型文件只用于本机复算，不提交到 GitHub。`results/a48_import_receipt.json` 是 A 的交接来源凭据，不是 A 的源代码。A48 相关脚本需要先按 `external/README.md` 恢复 A 的交接包和缓存，详见 `docs/A48_RESULTS.md`。

测试划分曾用于早期开发，不是独立盲测；结果中的 seed 129 敏感性和负结果按原样保留。
