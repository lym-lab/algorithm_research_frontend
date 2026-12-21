# A046 第七阶段研究增量

第七阶段继续使用 A046_Stage5_Evaluation_Delta.zip 和 A046_Stage6_Evaluation_Delta.zip 的研究入口，归档摘要分别为 0979f0c3314682c2389e876ceb0024a6115448db78ceefd9232374c9994bdbe9、67999f05ffa5b8c58deefcba7c6c0eada8e2dd0459b7469306cf24a4b138fa47。把两份前序增量应用到独立 B 副本，再按算法目录路径叠加本包的两个 Python 文件。STAGE7_DELTA_FILES.csv 登记增量文件摘要及被替换文件的旧 SHA256。

第七阶段新增独立提取子进程。每次提取只收落盘 WAV 路径、位宽和种子，启动时接收权重与位置模式。原 API、权重、正式 Stage 2 门槛、数据挑选、攻击和指标由既有代码执行。每个运行分区写独立 CSV、运行回执及解码进程 JSONL。既有框架回归测试 42 项中 41 通过、1 项因 PESQ 依赖缺失跳过。

## 复核命令

从独立算法目录 algorithms/group_a046_discretewm 执行。添加成员 A 固定提交 3acd44666656dcbb31a2a67f042bea5dbe8c8d29 的仓库根目录至 PYTHONPATH。权重取交接包中的正式 stage2.pt，按报告核对摘要。运行格式如下，替换 MODEL 与输出路径。循环的完整命令见复用阶段六目录的 scripts/run_formal.sh。

```bash
export DISCRETEWM_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export STAGE7_WORKER_LOG="$PWD/formal-worker.jsonl"
python -m experiments.stage7_independent --config configs/stage6_formal_minimal.json \
  --checkpoint "$MODEL" --checkpoint-sha256 df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129 \
  --checkpoint-role formal --model-revision 3acd44666656dcbb31a2a67f042bea5dbe8c8d29 \
  --position-mode fixed --condition clean --out formal-clean32-fixed.csv
```

先运行两个模式的 32 位 clean，再把条件替换为 --condition gaussian --condition scale90 --condition mp3_64 运行两个模式。最后对两个模式添加 --payload-bits 8 --condition clean。每个分区使用独立的 STAGE7_WORKER_LOG 和 --out。运行脚本将每个分区限制在 150 秒，记录退出与实际完成状态。

在同样的研究工作目录组织下，scripts/audit_inputs.py 核对交接输入，scripts/collect_stage7.py 使用前序匹配键及分母汇总，scripts/plot_stage7.py 用汇总 CSV 生成新图。源码包不附模型、完整语料、旧全量实验或部署内容。supplier_curves/ 为交接包中的训练曲线原件。evidence/ 留存六次运行回执、独立进程 WAV 哈希、供应方选择摘要和框架测试日志。按 CSV 列名导入位串时使用文本类型，避免丢失前导零。
