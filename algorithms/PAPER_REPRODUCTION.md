# A053 论文复现核查

对照论文为 Yamni 等人 2023 年的 *An efficient watermarking algorithm for digital audio data in security applications*。本项目复现了 486 点分帧、五层 DTCWT、FrCT、每帧一位、水印加扰与盲提取，也实现并测试了 MPI 分帧处理。以下核查分别记录按论文流程运行、PCM16 校准和候选能量定义的结果。 [原论文](https://doi.org/10.1038/s41598-023-45619-w)

## 原始素材和实验环境

按论文表 2 的编号核查了五首曲目。公开页面中能确认两个名称和录音编号，其余三个编号在本次查询中均返回 404。两个可访问页面显示的是 MP3 播放流，论文使用的是 WAV。作者使用的 WAV、裁剪起点、PCM 转换参数和文件校验值尚未取得。Looperman 的公开条款限制自动下载和未经明确授权的算法开发用途，本次检索只用于核对页面与曲目信息。 [论文表 2](https://www.nature.com/articles/s41598-023-45619-w/tables/2) · [Looperman 条款](https://www.looperman.com/help/terms)

| 论文曲目 | 编号 | 本次核查 |
| --- | --- | --- |
| 古典 | `5360279-0234295` | [DTDCAS 的 Congo](https://www.looperman.com/tracks/detail/234295) |
| 说唱 | `5460389-0236865` | [页面返回 404](https://www.looperman.com/tracks/detail/236865) |
| 爵士 | `5378703-0236794` | [页面返回 404](https://www.looperman.com/tracks/detail/236794) |
| 流行 | `0966004-0236621` | [putoninjapan 的 A Ella Le Gustan Grandes Feat Kagami Aoki](https://www.looperman.com/tracks/detail/236621) |
| 摇滚 | `3294503-0236832` | [页面返回 404](https://www.looperman.com/tracks/detail/236832) |

实测使用仓库已有授权替代曲目，每段 60 秒、44.1 kHz 单声道 PCM16，按 `floor(采样点数 / 486)` 嵌入 5,444 位。论文表 3 的 60 秒条目列出 5,438 位，150 秒和 180 秒条目列出同一个载荷长度。实际时长、分段舍入与末尾处理仍需作者数据确认。论文 MPI 使用 4 台 Raspberry Pi 4B。本组有单台华为云 ECS 的 1、2、4 进程数据，可对照加速趋势，8、16 核的跨节点表现仍未验证。 [论文表 3](https://www.nature.com/articles/s41598-023-45619-w/tables/3) · [本组 MPI 计时](README.md#华为云-ecs-重复计时)

## 公式与变换的可核查范围

- **能量缩放。** 论文式（17）印出的区间起点是 `floor(E/Δ)`，式（21）的判决却用 `floor(E/Δ)×Δ` 作为区间起点。式（16）印出的系数缩放为 `E/E目标`。若 `E=Σ|c|²`，应用该缩放后的能量为 `E³/E目标²`。本组按式（21）取量化目标，再按 `sqrt(E目标/E)` 缩放。用 `E=0.34`、`Δ=0.20` 验算时，照排印公式嵌入的 0 和 1 都会被判成 0。 [原论文式（16）–（21）](https://doi.org/10.1038/s41598-023-45619-w)
- **幅度缩放。** 即使采用自洽公式，当比特 0 的能量中心为 0.25，音频振幅乘以 1.2 后，平方能量会变成 0.36。按 0.20 取余，判决值为 0.16，越过 0.10 的半区阈值。论文表 13 报告的零误码无法从公开的绝对能量判决直接推出。 [原论文表 13](https://www.nature.com/articles/s41598-023-45619-w/tables/13)
- **FrCT 阶数与系数子集。** 若 FrCT 矩阵是酉矩阵，整个向量的平方能量保持不变，统一缩放所有系数再逆变换也与阶数无关。此前在样例上更换阶数，输出 WAV 的 SHA-256 相同。论文并行流程提及“前若干系数”，嵌入步骤又描述对 FrCT 向量量化。本轮测试了全向量、前 4 个和前 8 个系数。系数子集会使输出随阶数改变，论文没有给出子集长度。 [论文并行流程和嵌入步骤](https://doi.org/10.1038/s41598-023-45619-w) · [本组前序阶数对照](README.md#帧对齐与量化步长对照)
- **滤波器与能量定义。** 原文引用 Abdelnour–Selesnick 与 Kingsbury 的滤波器资料。本轮比较了现用滤波器、原生补边、较长滤波器，以及 Farras 首层配三组 Q-shift 系数。测试中 Farras 首层两棵树分别通过周期边界下的正交性验证。零误码结论仍未复现。2022 年前置论文第 5.1 节明确采用平方二范数，并先划分四个组。这里的二范数方案因此作为候选解释和敏感性实验。 [前置论文](https://doi.org/10.1016/j.eswa.2022.117325) · [Selesnick 的滤波器参考](https://eeweb.engineering.nyu.edu/iselesni/WaveletSoftware/standard1D.html) · [实验使用的 Farras 系数](https://github.com/fbcotter/pytorch_wavelets/blob/0351b9fab0067524289eea5ebfe246a337830cec/pytorch_wavelets/dtcwt/data/farras.npz)

## 论文表 7–16 的对照结果

对五首 60 秒替代曲目运行论文表 7–16 的 36 项条件。按修正式嵌入的平方能量版本分别以未校准和 PCM16 校准两种配置验证，共 360 次处理。另对六首 60 秒样本测试经 PCM16 校准的二范数候选配置，共 216 次。下表仅比较两批重合的五首曲目。平方能量版本未经校准的无处理 BER 为 0.19%，经校准后为 0%。原文未写明的处理参数固定为一套可复跑设置，包括 FFmpeg/libmp3lame 编码、SciPy 多相重采样、四阶零相位 Butterworth 滤波、确定性随机置零和 FFmpeg `atempo`。变速缩短文件时，只在实际可读取位上算 BER，缺失位另外记录。 [完整条件和逐曲目数据](results/a053-paper-protocol.json)

| 处理条件 | 论文 BER | 平方能量，PCM16 校准 | 二范数候选，PCM16 校准 |
| --- | ---: | ---: | ---: |
| 无处理 | 0% | 0% | 0% |
| 30 dB 白噪声 | 0% | 10.45% | 0% |
| 20 dB 白噪声 | 0% | 35.93% | 0.47% |
| 22.05 kHz 重采样往返 | 0% | 0.24% | 0% |
| 8 kHz 重采样往返 | 0% | 9.28% | 0.13% |
| 16→8→16 位重定量化 | 0% | 1.83% | 0% |
| 4 kHz 低通 | 0% | 3.27% | 0.07% |
| 500 Hz 低通 | 1.56%–1.60% | 47.78% | 39.60% |
| 300 ms、40% 回声 | 0% | 47.91% | 47.27% |
| 128 kbps MP3，直接判位 | 0% | 47.42% | 59.07% |
| 128 kbps MP3，盲补偿后 | — | 11.20% | 0.51% |
| 112 kbps MP3，盲补偿后 | — | 11.46%（3/5 段） | 1.01%（5/5 段） |
| 振幅乘以 1.2，直接判位 | 0% | 50.04% | 49.54% |
| 随机置零 10% | 0% | 47.33% | 47.94% |
| 右移 5 点，直接判位 | 0.027%–0.040% | 40.10% | 20.51% |
| 时长增加 1% | 5.09%–5.74% | 49.99% | 49.97% |

表中两项 MP3 盲补偿是本组提取端实验。六首长音频合计，二范数候选将 128 kbps MP3 的 BER 降至 139/32,664 位（0.43%），六首中有两首完整恢复。另用三个语音片段和同一古典录音的两个不同片段复查，五个片段经 128 kbps MP3 和盲补偿后共恢复 3,127/3,127 位。这个结果仍受素材、编码器和能量定义限制。低码率下也有整段拒绝，64 kbps 的六段中拒绝两段，32 kbps 拒绝四段。 [逐组数据](results/a053-paper-interpretations.json) · [论文鲁棒性表格](https://doi.org/10.1038/s41598-023-45619-w)

## 滤波器、能量解释和增益估计的边界

七个短片段上，三组 Farras＋Q-shift 的 128 kbps MP3 直接 BER 为 44.12%–44.39%，均高于本组现用系数的 42.66%。现用滤波器只量化前 4 或前 8 个系数时，直接 BER 为 38.03% 和 38.92%，仍远离论文的 0%。因此现有证据不足以用滤波器选择或改量化范围单独解释论文结果。 [滤波器与系数子集对照](results/a053-paper-interpretations.json)

用同样六首长音频比较固定放大的平方能量步长。平方能量步长 0.40 的 SNR 中位数为 33.65 dB，128 kbps MP3 盲补偿后 BER 为 5.22%；平方能量步长 2.00 的两项数据分别为 22.03 dB 和 1.23%。使用 0.20 步长的二范数方案并做 PCM16 校准后，两项数据为 35.18 dB 和 0.43%。这组对照支持按能量尺度调整量化余量的思路。 [长音频能量与步长对照](results/a053-paper-interpretations.json)

对二范数版本再做已知载荷的增益诊断。保持已对齐帧和量化参数固定，枚举 0.8–1.2 的恒定增益范围内所有判决翻转点，为每首音频分别取误码最低的区间。即使提前知道每一位水印，最低仍是 128/32,664 位（0.39%），只比盲补偿少错 11 位。这确定了本批文件上单一倍率校正的边界。 [恒定增益诊断](results/a053-paper-interpretations.json)

## 当前复现结论

无扰动闭环、载荷数量级和并行加速趋势已验证。公开论文和附带前置文献支持复现平方能量嵌入流程，但现用实现于多项处理下未达到论文 BER。二范数候选在相同水印密度下得到更低的白噪声、重采样、重定量化和 MP3 误码。论文原算法的幅度、MP3、滤波、回声、置零和变速鲁棒性仍没有完整复现。

要进一步确定论文数字，需要作者的原始 PCM16 WAV、裁剪和预处理设置、每帧参考系数或原实现、确切滤波器与边界约定、能量公式及编码器设置。公开素材和公式目前足以完成有记录的对照，仍不足以判定作者实际采用了哪一种参数和实现。论文注明数据可向第一作者索取。 [论文的数据可用性声明](https://doi.org/10.1038/s41598-023-45619-w)

## 复跑

从 `algorithms/` 执行。先按[素材准备说明](README.md#准备五首实验音频)生成并核对五首替代曲目的 WAV，用 `wav_dir` 指向这些文件所在目录。再运行 `run_experiments.py` 生成带水印 WAV。令 `marked_dir` 指向包含 `<stem>_baseline.wav` 和 `<stem>_margin_0200.wav` 的实验输出目录。生成的 WAV 可保存在本地实验目录。输出 JSON 需要用新路径。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_paper_protocol.py \
  --workers 2 --marked-dir "$marked_dir" --compensation \
  --output ./paper-protocol.json "$wav_dir/"*_60s.wav

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_paper_interpretations.py \
  --workers 2 --farras "$farras_npz" --output ./filter-and-energy-study.json "$clips_dir/"*.wav

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_paper_interpretations.py \
  --workers 2 --variant norm_energy_pcm --marked-output ./norm-pcm-wav \
  --output ./norm-pcm-study.json "$wav_dir/"*_60s.wav

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_paper_protocol.py \
  --workers 2 --profile norm_energy_pcm --compensation --marked-dir ./norm-pcm-wav \
  --output ./norm-pcm-protocol.json "$wav_dir/"*_60s.wav
```
