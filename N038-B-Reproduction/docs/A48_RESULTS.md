# A48 严格输入复现与 B 端验证

2026 年 12 月 19 日更新。当前结果目录为 [a48_exact](../results/a48_exact/)。最终汇总通过覆盖检查后生成 [实验报告](../results/a48_exact/REPORT.md)。[听评说明](MOS.md) 可供两人分发和收回答卷。原始交接和旧实验目录保留。

## 2026-12-19 晚间修正：对照模型与攻击协议

- `dbn` 旧版三层 sigmoid DBN 的 RBM 预训练后首隐层饱和，监督训练几乎停在随机水平；`dnn` 旧版在原始输入上使用 dropout，10 轮明显欠拟合。修正版 v2 使用训练集全局输入标准化；DBN 改为两层 sigmoid belief layers 并加入隐层 batch normalization，DNN 首隐层加入 batch normalization 且取消 dropout。训练种子、数据、10轮预算和以选模 MSE 保存的规则不变。
- 10 个种子的 B 端验证结果：DBN 由 1,761,208 个误码降到 600,787 个（BER 17.055409%），DNN 由 1,201,328 降到 424,525 个（BER 12.051605%），每次仍为 3,440 幅图。旧版权重和逐种子报告在 `N038_legacy_controls_v1`。
- 用同一批新权重重跑固定测试：DBN 误码 1,135,289 / 6,021,120（BER 18.855113%），DNN 803,584（BER 13.346088%），旧版分别约为 50.012257% 和 34.993108%。测试集仍受早期开发暴露影响，不能当作盲测。明细见 [test/summary.csv](../results/a48_exact/test/summary.csv)。
- 攻击协议改为 `a48-pcm16-prepost-v2`：攻击前后使用 A48 `core.pcm` 的 floor PCM16 约定（`floor(x*32768)/32768`），全部基础扰动与扩展扰动重新计算，不复用 v1 扫描。接收端仍使用固定起点，不做盲同步；时间尺度、抖动和随机删除的结果不能解读为同步恢复成功。v1 攻击记录在 `N038_legacy_attacks_v1`。
- 新增 DCNN 激活消融（论文表 11 的 DCNN 对照行）：DCNN+ReLU 验证/测试 BER 8.665459%/9.454587%，DCNN+Swish 2.731508%/3.070043%，DCNN+sigmoid 49.998240%/49.985418%，DCNN+tanh 9.378747%/10.389579%。本地 DCNN+sigmoid 未越过随机；额外单种子 42 轮早停诊断也未改善，不能把论文表 11 数值视为已复现。另做的单种子诊断中，仅对 DCNN 输入做全局标准化后 ReLU 验证 BER 可降到约 2.02%，但 sigmoid 仍约 49.99%；再给卷积加入 batch normalization 的 DCNN v2 单种子 ReLU 可降到约 0.61%、sigmoid 约 15.13%。这些诊断未进入正式权重，因为会改变 DCNN 全部主结果并要求重跑攻击。
- 按论文的 10–100 轮、patience=10 训练预算做了单独的验证集补充：CNN 从固定 10 轮的 3.277% BER 降到约 0.750%，DCNN+ReLU 从 8.665% 降到约 2.721%；DNN 和 DBN 分别为约 12.280% 和 17.890%，没有改善。该补充不替换主测试权重，测试和攻击均未重跑；说明固定 10 轮的 CNN/DCNN 存在欠拟合，而 DNN/DBN 的瓶颈不是单纯延长训练。见 [BUDGET.md](../results/a48_exact/BUDGET.md)。
- 当前验证结果见 [summary.csv](../results/a48_exact/summary.csv)，完整测试和音质汇总见 [REPORT.md](../results/a48_exact/REPORT.md)；完整 Accuracy/Precision/Recall/F1/Sensitivity/Specificity/FPR/FNR/MCC/Kappa 表见 [CLASSIFICATION.md](../results/a48_exact/CLASSIFICATION.md)。B 的 ECC/RSA/DH/ElGamal 功能规格和论文安全表无法计算的原因见 [SECURITY.md](../results/a48_exact/SECURITY.md)；论文表 4、5、12 维持 NA。

## 输入更正与主模型重放

校验两份清单、A 的 947 个归档文件及 34 个接口文件。41 条源录音经核对，29 个训练导出片段和 6 条验证录音均与 A 逐字节匹配。[输入核验](../results/a48_exact/data_contract.json) 的 test_audio_read_this_run 仅描述训练数据准备阶段。单独的测试和听评入口会使用完整清单。

补交的 freesound-686528.wav 与预期 SHA-256 完全一致。旧版 3,516,673 个采样点中有 165 个相差 1 个量化单位，涉及 54 段中的 32 段。第 130 至 134 秒相差 6 点，使每个种子有 13 至 17 个选模块改变。详见[差异记录](../results/a48_exact/replacement.json)。因此 B 端重新初始化所有模型并按同一协议重新选模。

A 的 10 份冻结模型本地重放误码合计 30,292 位，各种子合计均与归档一致。3,440 段中有 3,432 段混淆计数相同。[剩余 8 段](../results/a48_exact/replay_differences.csv) 均在种子 129。两端输入 WAV 已一致，尚不能确认预测差异的具体原因。旧版合成自检的音频哈希差异仍应单列。种子 129 贡献 30,289 位误码，不能剔除。

## 评测约定

- 当前[分组清单](../data/a48_exact_manifest.csv)保留早期 B 划分供审计。短片训练和模型结构沿用下文历史记录的定义。验证汇总中的 full 与 matched_files 现均含 344 段，不能重复相加。nonoverlap 为相同权重下排除选模时间重叠的 332 段。
- 冻结测试先记录 130 份 B 权重及 10 份 A 权重的哈希，用 test 分区独立生成载荷，按固定位置和阈值处理 6 条录音的 588 段。早期开发曾用其中 5 条训练、1 条验证。此次测试可评价该固定协议的跨录音表现，不能证明全项目从未见过这些录音或说话人独立。
- 基础扰动遵循下文的 64 kbps MP3、1.05 倍变速和 4 kHz 低通。三种传统方法与神经对照全部重新嵌入、重算，不再复用旧扫描。当前协议为 `a48-pcm16-prepost-v2`：攻击前后统一做 A48 兼容 PCM16 量化（`floor(x*32768)/32768`），文本字段和覆写逻辑见各 JSON 的 spec；接收端仍使用固定起点，不做盲同步恢复。v1 攻击结果在项目外 legacy 目录，不混入当前报告。
- 扩展组使用 30、20、10 dB 加性高斯噪声，增益 −6 dB，librosa 保时长升高 2 半音，抖动参数 0.001（每点以 0.0005 概率删除，再随机重复同数采样点），均匀随机起点连续删除 5% 后尾部补零，以及中间 5% 置零。相同种子、录音及起点共享随机数种子。全部从水印 PCM16 独立施加，不按标签对齐。强度为项目选定的子集。
- 另以种子 121 单独运行 100 轮计时，单进程单计算线程，每 10 轮记录累计耗时、采样 RSS 和损失。DBN 累计耗时含预训练。本机有并发负载，不能与 A 的 Linux 运行时间直接排名。
- [功能往返](../results/a48_exact/roundtrips.csv)覆盖 10 幅二值图及四类同明文对照。每幅原图打包为 32 字节，项目映射为 1,024 位。标准接口计时含密钥生成，项目映射含图像生成，计时范围不同。50 次均正确恢复，仅验证功能。论文安全百分比无可核算定义，不据此计算。

## 严格版复跑

在项目根目录用 PowerShell 运行。上级目录保留 raw、补交 WAV、两份 JSON、两个 ZIP 和论文。工程内保留 external 快照、首次导入凭据和 data/manifest.csv。全新执行请使用空的 data/cache/a48_exact 和 results/a48_exact 目录的独立副本。当前攻击协议默认全量重算基础扰动；旧协议缓存不会匹配，只有在同一协议内才允许显式 `--reuse-verified` 复用。

    $py = '.venv/Scripts/python.exe'
    & $py -B -X utf8 scripts/prepare_a48.py
    & $py -B -X utf8 scripts/build_a48_blocks.py --workers 6
    & $py -B -X utf8 scripts/check_a48_data_contract.py
    & $py -B -X utf8 scripts/run_a48_b.py --workers 5 --threads 3
    & $py -B -X utf8 scripts/time_a48.py
    & $py -B -X utf8 scripts/attack_a48_b.py --methods neural qim phase ssaw --workers 4
    & $py -B -X utf8 scripts/attack_a48_b.py --methods neural qim phase ssaw --extended --workers 4
    & $py -B -X utf8 scripts/audit_exact.py
    & $py -B -X utf8 scripts/mos_a48.py make
    & $py -B -X utf8 scripts/finish_a48.py

以下保留 12 月 18 日以来的详细验证记录，部分段落仍含旧版数字和旧结果路径，仅用于追溯；当前模型、攻击协议和汇总以本节上方及 [REPORT.md](../results/a48_exact/REPORT.md) 为准。

## 详细验证记录（含 12 月 18 日旧版）

2026 年 12 月 18 日。B 端已完成 10 组配置各 10 个种子的训练，以及 5 种方法在 4 种条件下的验证。最明显的共同问题是去同步。使用 1.05 倍变速后，所有方法均未完整恢复任何一幅水印。无攻击时，Adam 同架构对照完整恢复 3438/3440 幅，A 的冻结模型恢复 3093/3440 幅。两者的逐种子 BER 差异受种子 129 强烈影响。

## 如何使用结果

- [模型比较](../results/a48/summary.csv)和[扰动比较](../results/a48/attack_summary.csv)按十次独立运行汇总。BER、Accuracy、Precision、Recall 和 F1 都采用 0 到 1 的比例。下表为方便阅读已将 BER 换算为百分数。
- [逐种子结果](../results/a48/by_seed.csv)、[逐录音结果](../results/a48/by_recording.csv)和[逐种子扰动记录](../results/a48/attack_by_seed.csv)可用于复核。每组的训练历史、最佳权重及逐段误码在 results/a48/runs 下。每条扰动记录在 results/a48/robustness 下。
- full 使用 6 条验证录音的 344 段。nonoverlap 每个种子去掉 12 个与选模时间交叉的片段，保留 332 段。matched_files 只包含 WAV 哈希一致的 5 条录音，共 290 段。后两项沿用相同权重，均属验证子集，未重新选模。

## 数据和交接核验

补充 ZIP 的 SHA256.json 列出的 947 个文件全部校验通过。B_A48 目录中的 34 个文件与第一次交接一致。两份 JSON 中的项目 ID、音频记录和已知分组相符。划分取自 partitions_v1.json，音频清单中的早期 split 为空。41 个原文件哈希与 B 既有清单逐项对应，实际重新读取了训练和验证的 35 个原文件。见[分组表](../data/a48_manifest.csv)和[校验记录](../results/a48/data_verified.json)。

29 个训练片段及其拼接 PCM 哈希均匹配。6 条完整验证录音中有 5 条完全匹配。freesound-686528 的原始 MP3 哈希和转换后长度均一致，但转换 WAV 的预期哈希以 cabbea41 开头，本地以 bf89eea2 开头。使用 SoundFile 的 float32 解码、声道均值、SciPy 多相重采样和 PCM16 写入。对这一条使用本地 WAV，所有本机对照共享相同输入。若要逐字节对齐，可向 A 取回 data/prepared/freesound-686528.wav。后续严格复跑应在单独的结果和缓存目录进行。

对照从头初始化，未沿用旧 B 权重。本轮未读取 A 划分的测试音频。旧 B 开发实验在划分确认前用过这 6 条，其中 5 条用于训练，1 条用于验证。因此本报告仅支持固定划分上的验证，不能声称全项目从未接触测试录音或已验证说话人独立性。

## 主模型复核及训练方法

采用补充包 two/compact.py、two/formal_a.py 和 two/tasks.py 的样本定义。训练每条取第 60 到 64 秒，选模每条取第 130 到 134 秒。验证每 4 秒一段，不足 4 秒的末尾合并到前一段。按种子、分区、录音 ID 和起始采样点生成 16×16 二值图。A 的实验映射把每幅图序列化为 1024 位，每段得到 32 个 1×128×128 系数块，每块输出 32 位。提取只使用接收波形和公开选位信息。映射的可逆性不能证明密码安全性。

使用 A 已训练的 10 份权重重放主模型，各种子误码合计均与归档一致。3440 段中有 3432 段的混淆计数完全一致，[其余 8 段](../results/a48/replay_differences.csv)均属于种子 129，涉及两条 LibriVox 和一条 FreeSound。不能把全部差异归因于转码。主模型合成自检以前还出现过音频哈希差异。A 使用 Linux，B 使用 Windows，两端库版本和运算顺序可能影响临界值，确切原因未确定。

B 在相同输入上训练 130 次，种子 121 至 130。单次 928 个训练块、192 个选模块、11008 个验证块。每次训练 10 轮，批量 32，学习率 0.001，在 sigmoid 输出上计算 MSE，以最小选模 MSE 保存权重。B 使用 PyTorch 生成批次顺序，A 的无梯度训练使用 NumPy。A 的主权重只用于复核，B 的同架构对照按 A 的初始化方法重新生成权重。SGD 动量 0.9，Adam 采用默认参数。四个普通网络均用 Adam。当前 v2 DBN 为两层 sigmoid belief layers，先按层做 5 轮 CD-1 预训练，再监督微调；DBN/DNN 都使用训练集全局输入标准化，并在隐层加入 batch normalization。新增 DCNN 激活消融为 DCNN+ReLU/Swish/sigmoid/tanh，对应论文表 11 的 DCNN 对照行；A48 架构的 act_* 行是另一组激活敏感性对照。v1 的三层 DBN 和带 dropout DNN 仅保存在项目外 legacy 目录。运行时有并发任务，耗时仅供本机记录。

| 方法 | 错误密文位 / 3522560 | BER 百分比 | 完整图像 / 3440 |
| --- | ---: | ---: | ---: |
| A 冻结模型本地重放 | 30292 | 0.859943 | 3093 |
| 同架构 SGD | 36683 | 1.041373 | 3085 |
| 同架构 Adam | 2 | 0.000057 | 3438 |
| CNN | 115431 | 3.276907 | 23 |
| DCNN | 305246 | 8.665459 | 9 |
| DNN v2 | 424525 | 12.051605 | 0 |
| DBN v2 | 600787 | 17.055409 | 0 |

种子 129 贡献了 A 的 30289 个误码和 SGD 的 36671 个误码。保留全部种子后，Adam 和 SGD 对 A 的双侧配对 t 检验 p 分别为 0.3434 和 0.3427。仅以十个种子配对，未作多重比较校正。均值的 95% t 区间保留未截断值。差值方差为零时 p 留空。不得仅按总误码宣布优化器有显著优势。去掉选模重叠段后，A、SGD、Adam 分别错 29151、35321、2 位。

固定 A48 稀疏共享结构和 Adam，分别训练 SGELU、ReLU、Swish、sigmoid 和 tanh。这里把原文的 tangent 解释为 tanh。每个种子下五组权重张量摘要各不相同，选模 MSE 有差异，但最终各组均只有 2 位误码。该实验未显示激活函数的 BER 排名。各方法结构和训练预算是项目实现选择，表中数值不能视作作者原模型的严格复刻。

## 扰动比较

| 方法 | 无攻击 | MP3 64 kbps | 1.05 倍变速 | 4 kHz 低通 |
| --- | ---: | ---: | ---: | ---: |
| A 冻结模型 | 0.8599% | 2.3625% | 49.6409% | 5.3002% |
| DCNN | 8.6655% | 10.1586% | 49.7235% | 14.1776% |
| QIM | 0.0000% | 3.5768% | 45.3150% | 1.9348% |
| 相位编码 | 0.0009% | 0.2589% | 45.2255% | 0.1105% |
| SSAW | 37.1554% | 38.0042% | 48.2202% | 41.0027% |

每个条件均有十个种子、3440 张图。该表按 `a48-pcm16-prepost-v2` 重新嵌入、重算，攻击前后统一 A48 兼容 PCM16 量化；接收端无同步恢复。变速采用 A 的相位声码器，长度仅在末尾截断或补零。低通采用四阶零相位 Butterworth。MP3 经 FFmpeg 的 libmp3lame 编解码。A 的冻结模型在 MP3 下完整恢复 817 幅，A 归档为 823 幅。使用本地对照结果进行配对。表中的 SNR 字段指嵌入前后的音质。

原来的低速传统基线无法容纳 4 秒内的 1024 位。为统一有效载荷，本轮三种本地实现均在起始 32 个不重叠的 1024 点帧上每帧写入 32 位，覆盖前 2.048 秒。QIM 量化频谱幅值，SSAW 分摊总计 4% 的帧 RMS 到 32 个正交扩频码，相位编码使用 32 对相邻频点。主方法在公开选定的位置嵌入，方法间的覆盖位置、音质和侧信息不同。SSAW 在该载荷下无攻击误码率已经偏高。以上设置不代表这三类算法的性能上限。

## 复跑

在 N038_reproduction 目录用 PowerShell 执行。依赖、脚本与配置摘要见 [环境记录](../results/environment_verified.json)。已完成的组会复用本地缓存及检查点。要全新复跑，请在独立项目副本中保留原始数据、两份清单、两个交接 ZIP、external 快照、results/a48_import_receipt.json 及 data/manifest.csv，使用空的 data/cache/a48 与 results/a48。

    & .venv/Scripts/python.exe scripts/prepare_a48.py --allow-local-validation
    & .venv/Scripts/python.exe scripts/build_a48_blocks.py --workers 4
    & .venv/Scripts/python.exe scripts/check_a48_data_contract.py
    & .venv/Scripts/python.exe scripts/run_a48_b.py --workers 2 --threads 3
    & .venv/Scripts/python.exe scripts/attack_a48_b.py --workers 3
    & .venv/Scripts/python.exe scripts/attack_a48_b.py --methods neural --workers 2
    & .venv/Scripts/python.exe scripts/summarize_a48_b.py
    & .venv/Scripts/python.exe scripts/summarize_a48_attacks.py

省略 --allow-local-validation 时会严格要求全部 WAV 哈希匹配。当前结论限于 A48 的短片训练、固定验证和三种主要扰动。独立测试、20 人真人 MOS、安全百分比、其他扩展扰动的全量比较和 100 轮独立性能曲线未纳入本报告。
