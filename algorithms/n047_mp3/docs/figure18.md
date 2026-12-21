# 图 18 同步重建与每帧容量核查

## 结论

已独立实现 PCM 裁剪、分析滤波器组、正向 MDCT、按接收端参数重新量化、Huffman 编码和 MP3 写回。4 份原样对照重建后水印逐位一致，其中 2 份整文件逐字节相同。其余 48 份重建音频能播放，但按原物理位置提取的 NC 只有 0.471–0.526，全部低于 0.9。该结果只适用于本次参数和文件。增强版的纠错和能量包络没有参与这组实验。

![容量上限及裁剪后提取的归一化相关性](../results/figure18.png)

左图比较理想容量和实际负载，右图显示每个裁剪量下 4 段音频的均值与范围，横轴按测试档位排列。 [52 次实测](../results/figure18.json) · [日志](../results/figure18.log)

## 容量问题

[论文](https://doi.org/10.1007/s11042-024-18202-2) p. 64644、图 17 给出逐帧 `main_data_begin` 向量并说明使用 Huffman 编码。§4.4 p. 64655 明确称本方法每个 MP3 帧嵌入一位。§4.3 p. 64651 步骤 8 另提到对被测特征计算校验值，但没有给出校验值的构造、长度以及与算法 2 中逐帧差值的对应关系。上游 `insertion_feature.m` 接受外部 watermark，旧的 MD5 示例是注释，无法据此确定论文负载。早期核查遗漏了 §4.4 的具体数字，现已修正。

| 输入 | 理想上限，位 | 有可用 region2 位点的帧数 | 本实现完整 Huffman 负载，位 | 平均位数/帧 |
| --- | ---: | ---: | ---: | ---: |
| 1272-128104-0000 | 226 | 196 | 1418 | 6.27 |
| 1272-128104-0001 | 186 | 168 | 1088 | 5.85 |
| 1272-128104-0002 | 479 | 438 | 3005 | 6.27 |
| classic15 | 583 | 537 | 4327 | 7.42 |

计算以每帧一个 9 位指针值为一个 Huffman 符号，码表单独登记，不计入负载。在这种解释下，四段音频均超过一位上限。`--one-bit-per-frame` 会明确报告容量不足并在创建输出前退出，绝不截掉负载。其余实验为检验后续步骤，沿用每帧最多 32 个候选的多位方案。该对照无法排除作者采用了其他表示，尤其应向作者确认是否做过二值化、分组或取校验值，以及如何恢复算法 2 所需的逐帧数值。

## 图 18 的实现选择

- 按 p. 64645 正文在物理位置 NC 低于 0.9 后尝试同步。算法 1 的比较方向相反。参考 §4.1 式 1，对压缩位串计算归一化内积，密钥中的参考位用于测量和完整性核对，不用于补回缺位。
- 图 18 的参数提取箭头来自待测 MP3。本实验从接收文件读取各粒的块类型、通道模式、global_gain、subblock_gain、preflag、scalefac_scale、比例因子和 SCFSI 复用位。按原始编码帧网格计算，送给 FFmpeg 的解码流去掉 Info/Xing 及外围标签，避免自动去掉编解码延迟。每帧必须解出 1152 个采样点/声道。
- [hybrid.py](../n047/hybrid.py) 依据作者解码侧滤波器与变换的归一化转置构造分析过程。使用 512 项合成窗、32 子带、长短窗、起止窗、混合块、奇数子带频率反转、反向混叠旋转及中侧声道处理。频带布局遵循固定版本的 `scalefac_range.m`。强度立体声显式拒绝，未单独验证混合块实录。可对照 [LAME 的分析滤波及 MDCT 源码](https://raw.githubusercontent.com/rbrito/lame/master/libmp3lame/newmdct.c)。
- 重新量化依据[上游检测器第二步](https://github.com/SalmaMasmoudi/MP3tamperdetection/blob/2a9cbea112dc0a1915bd1831d9b35612bcfdf4f5/MP3_double_encoding_detector.m)和 `requantizer.m`，按谱线应用反向幂律。量化指数为调整后的增益减 210、除以 4，再减去比例因子衰减。谱线绝对值除以 2 的该指数次幂，再取 3/4 次方、按最近整数舍入并恢复正负号。
- [rebuild.py](../n047/rebuild.py) 复用接收端 Huffman 表号、big_values 对数、count1 表和各粒主数据预算。重编码码字、linbits 和符号位，按 bit reservoir 逻辑地址散写回物理字节。超出码表范围时限幅，超出位预算时优先将编码顺序靠后的数对清零，count1 在预算边界截断，余位填 1。局部裁剪后末尾补零，以保持帧数。以上都是为得到可验证码流而作的实现选择，作者没有给出相应写回细节。日志记录裁剪、限幅和预算影响。
- [figure18.py](../n047/figure18.py) 先重建再读位。重建函数的输入仅有待测文件、其帧参数、解码样本及裁剪量。物理地址结果与谱线地址诊断分开返回。谱线诊断只查询当前普通长块 big_values 中仍非零的符号，消失、变短块或转到 count1 均记为缺位。子集 NC 即使为 1，也不能据此宣称恢复完整水印。实验额外要求恢复位串完全相同才报告同步成功。

## 控制变量与失败分析

Windows 11，Python 3.14.7，NumPy 2.5.5，FFmpeg 9.0.1。沿用原论文实验的 3 条 LibriSpeech 语音及作者音乐样例。原样对照不剪。普通转码和局部静音再转码各 4 段，每段分别去掉开头 0、1、10、576、1105、1152 个每声道采样点。10 是上游另一种直方图检测器的示例值，576 和 1152 对应一粒及一帧，1105 来自本机 LAME 文件报告的跳过采样数。它们均为测试假设。脚本检查主数据写回前后的帧偏移、结束位置和侧信息，并实际用 FFmpeg 解码保存的文件。

原样重建改变的字节数依次为 15、0、209、0。两份非逐字节相同样例解码重叠部分的 PCM SNR 分别为 120.8、112.2 dB。该数字只衡量同一音频的分析再合成误差，不能代替嵌入音质或 ODG。重编码会重新分配每粒的编码长度和储备池。沿用接收端位预算，可以很好地重建接收文件，却没有把原来存放水印的位置搬回去。增加裁剪量还会改变谱线的相位和符号，部分数对会被限幅或因预算不足丢失。

### 附加对照

1. [幅值筛选](../results/figure18_carriers.json) 将四段全部先统一成 44.1 kHz 双声道 128 kbps，独立比较最小量化幅值 1 与 3，未用纠错或能量包络。按谱线地址读取，普通转码后完整恢复从 0/4 变为 1/4。幅值 3 的嵌入 PCM SNR 降至 39.8–43.5 dB。成功的 0002 在零裁剪重建前已经可读，不能把恢复归功于重建。
2. [发送端重复校准](../results/figure18_reselection.json) 在 7 个文件上，嵌入后先模拟同配置转码，丢失或翻转的位换到后续未使用的候选位置，从原输入重新嵌入，最多 6 次。完全复用校准流程时 7/7 可按谱线完整读取。独立改用 16 位 PCM 中转时仅 1/7 能读，静音转码为 0/7。重复校准组属于同链路自检，不能外推。
3. 7 份同配置自检虽然提取正确，但转码改变了 `main_data_begin`。以未受编辑的原样 BER 0 作基线，7 段全部误报。当前算法 2 对原音校准差值作逐帧等值判断，标出 1489/2453 帧。确认载体可读与验证音频完整性是两个独立问题。这个误报率属于当前补充实现。

## 运行

按 README 安装开发依赖并固定作者仓库，须保留 `fill_D.m`、`count1_parser.m` 和 `huffman_tables.m`。以下命令在主项目或 Fork 的算法目录执行。CLI 实验需要系统 FFmpeg，未切换线上服务。

```powershell
.venv/Scripts/python.exe -m scripts.paper_experiment
.venv/Scripts/python.exe -m scripts.figure18_experiment
.venv/Scripts/python.exe -m scripts.figure18_carriers
.venv/Scripts/python.exe -m scripts.figure18_reselection
.venv/Scripts/python.exe -m scripts.figure18_plot
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

单文件入口。原样或转码的实验材料保存在 `.audit/paper-validation/` 和 `.audit/figure18/`。下例使用已经配对的真实语音和登记文件。最后一条命令专门检查每帧 1 位的容量，预期退出码为 2。演示输出路径须为新文件。

```powershell
$d = '.audit/paper-validation/1272-128104-0000'
$k = '.audit/figure18/1272-128104-0000/experiment.key'
.venv/Scripts/python.exe -m n047.paper detect "$d/protected-reencoded.mp3" $k --sync-cut 10
.venv/Scripts/python.exe -m n047.figure18 "$d/protected-reencoded.mp3" $k rebuilt.mp3 --cut 10
ffmpeg -v error -xerror -i rebuilt.mp3 -f null -
.venv/Scripts/python.exe -m n047.paper protect "$d/1272-128104-0000.mp3" strict.mp3 strict.key --one-bit-per-frame
```

对自备 MP3，可使用 `python -m n047.paper protect input.mp3 marked.mp3 registration.key --spectral-key` 额外保存谱线位置。检测的 `--sync-cut` 仅在 NC 低于阈值时触发一次。独立命令 `n047.figure18` 强制执行一次并输出重建 MP3，以便对照。所有校准密钥留在本机，CLI 只读取受信文件。
