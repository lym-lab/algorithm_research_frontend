# A 角色的 A48 交接包（未随本仓库分发）

B 的 `src/n038b/a48.py` 是一个适配器，用来接入 A 角色的 A48 冻结接口。A 的 `N038_A48_B.zip`、A 的权重和 A 的主方法代码属于 A 的交接内容，**没有**作为 B 的代码放入本仓库。

如需复跑 A48 相关路径：

1. 取得 A 的 `N038_A48_B.zip`；
2. 在仓库根目录运行：

   ```powershell
   .venv\Scripts\python scripts/import_a48_handoff.py <path-to-N038_A48_B.zip>
   ```

   它会把交接包解包到 `external/a48_<digest>/`，并生成 `results/a48_import_receipt.json`。

3. 原始 35 份输入的回放还需要 A 的 `N038_A48_results.zip`、源音频和原项目的 `data/cache` 布局；这些文件也没有随仓库分发。具体流程见 [A48 实验记录](../docs/A48_RESULTS.md) 和 [A 交接复核](../docs/A48_HANDOFF_REVIEW.md)。

`external/a48_*/` 被 `.gitignore` 排除。没有交接包时，`tests/test_a48_integration.py` 会自动跳过。B 的基线网络、攻击、指标和安全对照不依赖该交接包。
