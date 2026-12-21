# A046 第四阶段交付入口

> **历史记录（第四阶段）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](README.md)、[最终复现指南](docs/FINAL_REPRODUCTION.md) 和[最终评估](docs/research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

版本 `a046-stage4-v4.0.0`。由阶段三冻结 ZIP 独立解压开发。阶段三压缩包 SHA-256 为 `a9f3a05b947e3458d0ed991edcff64126c4feef5c2c94ca26140ed756114aaa8`，原包继续可恢复。所有旧项目路径仍在完整阶段四包内，阶段三工作快照及第三阶段完整工程另有归档。原始基线和统一 API 的源码逐字节保留。

| 要看什么 | 入口 |
| --- | --- |
| 当前完成与余项 | [PROJECT_STATUS.md](PROJECT_STATUS.md) |
| 原论文架构和张量形状 | [PAPER_MODULES.md](docs/stage4/PAPER_MODULES.md) |
| 精确恢复与唐丹霖 | [MEMBER_A_HANDOFF.md](docs/stage4/MEMBER_A_HANDOFF.md) |
| 研究指标与答辩材料 | [REPORT_MATERIALS.md](docs/stage4/REPORT_MATERIALS.md) |
| 部署与测试 | [DEPLOYMENT.md](docs/stage4/DEPLOYMENT.md) |
| 本地合并核对 | [MERGE_STAGE4.md](MERGE_STAGE4.md) |

阶段二 `dev-clean` 语音和原示例继续随包。第三阶段新增官方数据的全部成员已在开发环境精确恢复，三份原始冻结清单、下载校验信息和日志随包。新增大型 WAV 在组内数据包或恢复脚本获取。第四阶段原始归档另存小模型研究权重；Git仅保留经许可的小样例与结果。公开 WavMark 权重从发布源下载。

```sh
cd algorithms/group_a046_discretewm
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

中文图表用 Matplotlib 及已安装的 CJK 字体，绘图命令为 `python -m stage4.figures --docs ../../docs/stage4 --output plots --lang zh`，可用 `--font-file` 指定字体或 `--lang en` 生成英文版。前端使用课程上游 React 工程，已实际构建的本地 TLS 演示产物在部署文档所列目录。
