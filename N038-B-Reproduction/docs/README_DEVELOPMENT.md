# N038 论文复现 B 角色

> 历史开发说明：本文写于原完整工作区，部分路径和文件（A48 交接包、原始音频、权重、完整结果目录）未随 GitHub 快照分发。当前仓库说明以根目录 [README](../README.md) 为准。

此工程对应《A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security》的B角色任务。
论文PDF已核对，逐项证据见[原文核对记录](docs/PAPER_AUDIT.md)，当前进度见[状态记录](docs/STATUS.md)。

已接入 A48 补充交接包。当前结果、版本差异和复跑命令见 [A48 实验记录](docs/A48_RESULTS.md)。
请使用[严格版清单](data/a48_exact_manifest.csv)、[模型汇总](results/a48_exact/summary.csv) 和[听评材料说明](docs/MOS.md)。完整覆盖核验通过后会生成 [B 端结果报告](results/a48_exact/REPORT.md)、[分类指标附录](results/a48_exact/CLASSIFICATION.md)、[安全对照边界](results/a48_exact/SECURITY.md)、[训练预算补充](results/a48_exact/BUDGET.md) 和 N038_B_exact_results.zip。后者仅用于复核，权重、数据集、听评页及私人答卷保留在本机。
旧版 data/manifest.csv 与 B 的开发记录保留供追溯。新实验使用 121–130 号种子和同一套 A48 接收输入。

已实现三种传统水印闭环、攻击扫描、四类对照网络、RBM预训练、SGD/Adam、激活选择、指标、统计与安全往返验证。
DBN与DNN的v2修正版增加了训练集全局输入标准化和隐层归一化，旧版三重sigmoid DBN及带dropout DNN继续保留为独立实现；当前正式结果使用v2。新增论文表 11 对应的 DCNN+ReLU/Swish/sigmoid/tanh 激活消融；本地 DCNN+sigmoid 未训练成功，该负结果保留。
主方法复核和对照训练采用 A48 的短片训练与固定验证协议。冻结测试分开记录。真人听评需自愿参与者完成。
论文未公开的基线结构与攻击强度均按实现选择登记。

## 早期独立开发命令

在本目录的PowerShell中运行：

    & .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
    & .venv/Scripts/python.exe scripts/build_manifest.py --raw ../raw --output data/manifest.csv
    & .venv/Scripts/python.exe scripts/run_attack_smoke.py --audio ../raw/musan/speech/librivox/speech-librivox-0000.wav --grid configs/attacks.yaml --output results/my_attack_check.csv
    & .venv/Scripts/python.exe scripts/quality_smoke.py

小规模训练及检查点恢复：

    & .venv/Scripts/python.exe scripts/train_comparison.py --raw ../raw --model dbn_v2 --epochs 1 --rbm-epochs 1 --seeds 3802 --per-source 1 --output results/my_development_run

--model支持cnn/dcnn/dbn/dnn以及修正版dbn_v2/dnn_v2，--optimizer支持sgd/adam；激活支持relu/swish/sigmoid/tanh/sgelu。
当前正式DBN为两层sigmoid belief layers，先做逐层RBM预训练，再加入隐层batch normalization并监督微调；旧版三层sigmoid DBN仍可通过底层`build_model("dbn")`加载。当前正式DNN首隐层含batch normalization且不使用dropout。当前结果表中的`dbn`/`dnn`行分别由`dbn_v2`/`dnn_v2`模型训练。其他网络的激活可切换。
SGELU的--eta默认0.5；论文未给eta。tanh是对论文“tangent”的候选解释。
默认种子3801–3810用于未来十次独立训练；调试时显式传单个种子。
已有同名检查点会拒绝覆盖，重跑时换输出目录。

CLI可在设置源码路径后使用，无需安装工程到全局环境：

    $env:PYTHONPATH='src'
    & .venv/Scripts/python.exe -m n038b.cli --help
    & .venv/Scripts/python.exe -m n038b.cli security --output results/security_check.json

## 实验口径

- raw保留原始文件；manifest记录SHA-256及暂定29/6/6划分。正式冻结前还需核验录音、说话人和来源关联。
- 所有同源片段、水印版与攻击版使用同一split。训练载荷按源、片段和种子生成，验证载荷不同。
- 公开元数据与私有真值文件分开。提取器仅读取音频和公开参数。
- 当前攻击评测协议为`a48-pcm16-prepost-v2`，在攻击前后统一做A48兼容的PCM16量化（`floor(x*32768)/32768`）；接收端使用固定起点，尚未做盲同步恢复。同时报告全片与嵌入区域音质，注明只在前若干帧嵌入。
- QIM v3设置频谱RMS盲量化步长及PCM16下限；SSAW和Phase Coding为本地实现版本。
- 当前STFT缩放块是B端开发适配器，尚未证明足以训练有效提取器。主方法正式比较需要A的冻结PC-DWT/CSVD适配器与主网络。
- 无攻击和MP3下少量样本BER=0，不代表所有攻击成功。当前去同步条件失败明显，结果保留在CSV。
- 安全对照中ECC/RSA使用混合加密，DH是X25519+AES-GCM；不据此计算原文未定义的“security level 96%”。
- 统计单位使用独立录音或独立运行；重叠帧不能当作独立录音。配对t检验和t置信区间由真实重复结果计算。

新环境可使用python -m venv --system-site-packages .venv后安装requirements.txt。
本机验证的软件版本与源码/配置哈希记录在results/environment_verified.json。

