# 第四阶段增量合并说明

> **历史记录（第四阶段归档）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](README.md)、[最终复现指南](docs/FINAL_REPRODUCTION.md) 和[最终评估](docs/research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

登记版本 `a046-stage4-v4.0.0`。增量以阶段三冻结包 `a9f3a05b947e3458d0ed991edcff64126c4feef5c2c94ca26140ed756114aaa8` 为唯一比对基准。先在独立目录校验 SHA-256 并解压旧 ZIP，再解压第四阶段 delta 到第二个临时目录。`STAGE4_CHANGES.csv` 列出每个路径的阶段三与阶段四哈希，并标注新增或修改。先核对修改路径的旧哈希，再把增量文件按原目录完整覆盖到独立副本。完整包内另有 `STAGE4_FILE_MANIFEST.csv` 用于逐文件验证。两个工作目录均可完整恢复。

| 旧路径变化 | 原因 | 迁移方式 |
| --- | --- | --- |
| `algorithms/group_a046_discretewm/experiments/run.py` | 补录失真时间 `attack_ms`。失真异常也记录实际已用时间 | 若本地同文件有变动，仅合并 CSV 新列和 `attacks.apply` 前后计时。既有 `valid`、候选位和恢复率口径保持原有来源 |
| `PROJECT_STATUS.md` | 更新第四阶段交付状态和实测边界 | 工作说明文件，保留独立阶段三冻结 ZIP 以获取旧版 |
| 其余第四阶段路径 | 新增恢复工具、独立研究、部署变体、日志、图表和资料 | 可单独评审。`data/stage4` 是对照清单，正式语料和权重按下述策略管理 |

组内 Fork 为 `Wuhanyu405/algorithm_research_frontend`，正式分支为 `main`、`feature/discretewm-model-A` 和 `feature/baseline-system-B`。第四阶段未向任何分支写入。将实际代码合并到 吴涵语的本地分支时保留 唐丹霖的目录与接口，排除原始语料、公开预训练权重、研究 `.pt`、本地静态构建 ZIP、日志中的临时地址及代理证书。交付包与课程 Git 提交具有不同用途。部署示例中的 DNS 路径是占位，实际配置由获授权的部署环境提供。

阶段三的 `FILE_MANIFEST.csv` 随原路径保留，第四阶段使用独立 `STAGE4_FILE_MANIFEST.csv` 校验。清单自身的字节由发布 ZIP 的 SHA-256 覆盖。两个发布清单随完整包及增量包提供。
