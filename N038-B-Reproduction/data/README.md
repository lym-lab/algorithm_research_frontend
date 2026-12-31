# 数据说明

本仓库不包含原始音频、A48 导出的 35 个输入片段，也不包含 `data/cache`。只保留以下清单：

- `a48_exact_manifest.csv`：A48 严格协议的 41 条录音清单，包含原始路径、SHA-256、预处理哈希和帧数；
- `a48_manifest.csv`：A48 导入时的对照清单；
- `manifest.csv`：B 早期独立开发的清单。

原始录音、音频使用许可、A 的 `N038_A48_results.zip` 和 A48 输入缓存不随仓库分发。复跑 A48 路径前请按 `docs/A48_RESULTS.md` 恢复原始目录和 A 的交接包；只运行 B 的模型/攻击/指标单元测试不需要这些音频。

仓库中的 `data/cache/`、`raw/` 和 `external/a48_*/` 已在 `.gitignore` 中排除，避免把音频或 A 的代码错误提交到公开仓库。
