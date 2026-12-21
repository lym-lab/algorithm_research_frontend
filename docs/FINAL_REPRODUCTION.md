# 最终工程复现和运行

基础环境见 README。使用唐丹霖固定源码和 Stage2 权重，SHA256 df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129。每次运行前计算 SHA256，保持版本一致。Windows 使用 PowerShell Get-FileHash；Linux sha256sum。模型权重归档与代码分开。下载链接及提取码统一为 [根 README 的环境与安装](../README.md#5-环境与安装)，唐丹霖完整训练材料 A046_Handoff.zip 的供方 ZIP 哈希见该节。正式 Stage2 文件相对路径 `checkpoints/libritts_60min_stage2/stage2.pt`，6,562,133 字节。

## 独立神经环境

Linux: python3 -m venv neural-venv；安装算法 requirements.txt 后执行 neural-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'torch==2.11.0+cpu' 'PyYAML==6.0.5'。核对 torch.version.cuda 为 None。Windows 使用单独 Python 3.13 venv，依次安装算法 requirements.txt 及 GPU 官方 wheel（已验证 torch 2.11.0+cu126、NumPy 2.3.5、SciPy 1.17.0、PyYAML 6.0.5）。保留 A 原训练依赖 requirements-model.txt（训练版本与实测推理版本不同）。无 GPU 时使用官方 CPU 索引。以 PowerShell 为例（仓库根目录）：

    python -m venv neural-venv
    neural-venv\Scripts\python.exe -m pip install -r algorithms/group_a046_discretewm/requirements.txt numpy==2.3.5 scipy==1.17.0 PyYAML==6.0.5
    neural-venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.11.0+cu126

云端使用上文 CPU 版本，无需 CUDA。

设 A046_CHECKPOINT_PATH 为权重文件、A046_CHECKPOINT_SHA256 为上述哈希、A046_MODEL_REVISION 为 3acd44666656dcbb31a2a67f042bea5dbe8c8d29、PYTHONPATH 为仓库根及算法目录、DISCRETEWM_DEVICE=cpu、TORCH_FORCE_WEIGHTS_ONLY_LOAD=1。从算法目录用神经解释器运行 deploy.stage4.serve --frontend <已构建的静态目录> --host 127.0.0.1 --port 8001。静态配置需匹配浏览器的本地转发端口。ECS 独立服务脚本 deploy/stage8/install_neural_ecs.sh 接收经核验候选发布包、SHA256、提交和 Stage2 权重；仅在隔离 venv 已准备时运行，保留原基线服务。CPU线程1、并发1、最长4秒、systemd MemoryHigh1200M/Max1600M。Windows 默认最长8秒。

唐丹霖训练划分与原始环境见[正式训练数据及环境来源](model-data-provenance/README.md)。

## 最终研究复现

将 Stage4 冻结 dataset manifest 及 WAV 恢复于 data/stage4/matched；需保留原始 speaker/utterance、split 和所有 SHA256（原 reference manifest e9059a914e0d7c5fddcff6e7a3433400f49f22baa52768c5f16d8a2970572537）。数据来源恢复命令请查看 restore_frozen_libritts.py --help、docs/stage4 和 Stage4 原始归档；完整语料不在 Git。使用独立工作目录保存 CSV、JSONL 等新结果。以下为正式单组 Linux 命令（需进入算法目录且先设置 PYTHONPATH、设备变量）：

    export STAGE7_WORKER_LOG=/path/to/new-output/fixed.worker.jsonl
    python -m experiments.stage7_independent --config configs/stage6_formal_minimal.json --manifest /path/to/matched/manifest.csv --checkpoint /path/to/stage2.pt --checkpoint-role formal --checkpoint-sha256 df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129 --model-revision 3acd44666656dcbb31a2a67f042bea5dbe8c8d29 --position-mode fixed --condition clean --out /path/to/new-output/fixed.csv

其他组用 localized、--payload-bits 8、--condition gaussian --condition scale90 --condition mp3_64，独立 worker log、out 文件。审计参考 CSV --reference-sha256 与 --verify-formal-receipts 见 stage4.matched --help。原始评估与重建脚本保留在 docs/research/stage7/scripts，其中 run_formal.sh 参照原实验目录，audit_inputs.py/collect_stage7.py 需要 Stage3、Stage4 冻结归档及唐丹霖训练材料。绘图复现将 STAGE7_FINAL_RESULTS.csv 复制到新工作目录的 stage7-delivery/，在该目录的父目录运行 docs/research/stage7/scripts/plot_stage7.py；可选 input_sources/NotoSansCJK-Regular.otf。不要覆盖被冻结图表、CSV 或日志。依赖 matplotlib/numpy，PESQ 可选。

最终结果由评估日志和真实 WAV 决定，不能修改已冻结结果或把失败的模型替代为基线。

神经演示前端可使用真实短语音样例：在算法目录使用神经环境运行 python -m deploy.stage8.prepare_neural_demo --frontend <已构建目录> --checkpoint <stage2.pt>；只生成2秒公开朗读派生样例和真实诊断输出，原 CPU 样例不变。


## 实际演示版本

本地8.0.1 使用独立CPU与神经解释器，已验证18051/18052，均可用静态页面及预存WAV离线运行。云端基线7.0.0（18046→8000）、神经8.0.0（18048→8001）为已验收的独立systemd非root服务，保持loopback与严格SSH主机密钥检查。
