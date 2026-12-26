# A048 组训练源码与复跑说明

仓库收录了小组 `fix_repository.zip` 提供的 73k 三卡训练、消融、主评测、补充评测与 EMA 导出源码。入口为 [`run_queue.sh`](../training_source_code/run_queue.sh)，超参数见 [`paper_73k.json`](../training_source_code/configs/paper_73k.json)，调度、参数和评测口径见[训练包原始 README](../training_source_code/README.md)。

## 训练源码与发布权重的版本

公开训练目录的文件按随包的 [`SHA256SUMS`](../training_source_code/SHA256SUMS) 核验。正式 PaperFast Full 119 权重 Release 另含历史 `report/protocol/MAIN_QUEUE_SHA256SUMS`，其内容与[训练记录附带的历史摘要](../assets/group-a048/evidence/source_hashes.txt)完全一致。历史版本的入口为 `main_queue.sh`，且 `configs/paper_73k.json` 的摘要也与此处的公开训练包不同。目前可用的训练包用于复跑实验流程，逐文件还原产生正式权重的历史版本仍需原始 `paper_fast_3gpu.tar.gz`。

## 完整训练所需的本地文件

三卡完整训练使用 Ubuntu 22.04 x86-64、Python 3.10、PyTorch 和 torchaudio 2.1.0 cu121、FFmpeg、GCC 和 `flock`。公开仓库包含源码、配置、校验清单和许可证。启动前需要从有权限的原训练包和数据存储补齐以下文件：

| 放置位置 | 文件 |
| --- | --- |
| `training_source_code/eval_deps/` | 原训练包的离线评测依赖 |
| `training_source_code/paper_eval/` | `test_5s.npy` |
| `training_source_code/xattnmark/assets/` | `generator_base.pth`、`detector_base.pth`、`py310-headers.zip` |
| 仓库根目录下的 `dataset/` | `bank.npy`、`mixed.npy` |
| 仓库根目录下的 `weights/` | `encodec_24khz-d7cc33bc.th` |
| 仓库根目录下的 `.offline/` | 原 Linux 训练环境的离线 Python 依赖 |

补齐后进入 `training_source_code`，运行 `sha256sum -c SHA256SUMS` 核验所需文件，再运行 `bash run_queue.sh 0 1 2` 并查看 `runs/xattnmark-73k/queue.log`。课程演示仅需下载 Full EMA，可用 [CPU 推理流程](../README.md#5-环境与安装)启动。

本次提交已运行 `tests/test_queue.py` 和 `tests/test_integration.py`。前者模拟调度与重试，后者使用随机权重和原包测试片段验证 EMA 导出、独立推理及部分补评路径。五组完整训练的步数来自原始完训记录。 [完训审计](../assets/group-a048/evidence/status.json)
