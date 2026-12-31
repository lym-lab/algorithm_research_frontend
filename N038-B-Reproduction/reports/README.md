# B 的跨端复核证据

- `B_to_A.zip`：B 在 Windows 环境独立运行 A 的 V4 验证后回传给 A 的结果包，包含 `V4_return.zip`、`AB_summary.csv`、`V4_comparison.md` 和 `AB_differences.csv`。
- `V4_comparison.md`、`AB_summary.csv`、`AB_differences.csv`：上述返回包的可读副本。
- `B_pcm_check.json`：B 在自身环境运行 `check_pcm.py` 的结果；10/10 案例命中 B 原 PCM 摘要，固定 A 的 PCM/输入块时判决零翻转。

这些是 B 的独立验证结果。A 的 V4 客户端/接收端实现及其权重不在本仓库中；A48 主方法接口也不在本仓库中。V4 是 A 的新增扩展，不是论文原版 A48 的替代品。相关环境和 FFmpeg 版本记录在 `V4_comparison.md` 及返回包内。
