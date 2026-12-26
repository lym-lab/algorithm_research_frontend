# 第 53 组 · DTCWT–FrCT 音频水印复现（A053）

复现目标是实现论文 *An efficient watermarking algorithm for digital audio data in security applications*（Scientific Reports，2023）中的水印嵌入、盲提取和 MPI 并行处理。论文 DOI 为 [10.1038/s41598-023-45619-w](https://doi.org/10.1038/s41598-023-45619-w)。

平台方法 ID 为 `group_53_a053_audio_watermark`。

[原论文复现核查、完整实验覆盖与复跑命令](PAPER_REPRODUCTION.md)。

## 代码目录

| 路径 | 用途 |
| --- | --- |
| `src/` | Henon 映射、DTCWT、FrCT、能量量化、水印嵌入与盲提取 |
| `tests/` | 变换参考矩阵、正逆变换与无攻击 WAV 水印闭环测试 |
| `requirements.txt` | 单核算法的 Python 依赖 |
| `prepare_experiment_audio.py` | 从本地原始曲目生成五首实验 WAV，并核对历史输入 |
| `run_experiments.py` | 批量运行 SNR、BER 与三项鲁棒性对照 |
| `src/mpi_watermark.py` | MPI 分帧嵌入、盲提取与计时 |
| `api.py` | DTCWT–FrCT 的 HTTP 接口，返回 WAV 与 JSON 报告 |
| `src/compensated_extract.py` | 命令行盲增益与帧偏移补偿，支持平方能量与 L2 范数提取 |
| `run_paper_interpretations.py` | 滤波器、公式与能量定义对照，支持生成 L2 范数水印 WAV |
| `run_paper_protocol.py` | 复跑论文表 7–16 的处理条件 |

## 单核模块验证

在本目录下使用 Python 3.12 创建虚拟环境并运行测试：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

- `src/henon.py` 按论文第 5 页式（7）及式（9）至（11）计算 modified Henon 序列，以整段水印对应的序列均值为阈值，再执行 XOR。实现将 `x0, y0` 视为首次更新前的种子，余弦索引从 0 开始。论文给出了控制参数范围，未给出实验使用的六个密钥值。测试使用明确指定的参数。
- `src/dtcwt_transform.py` 使用 `dtcwt` 的 `near_sym_a` 和 `qshift_a` 滤波器，将 486 点实数帧两端各对称扩展 13 点，做五层变换，重建后裁回原长度。按第 4 页式（5）的形式，将库输出的交错低频行配对为 16 个复数，再将修改后的实部和虚部交错写回供逆变换使用。第 5 页给出了滤波器参考文献，具体滤波器组、两树相位约定和边界规则仍需与作者实现核对。
- `src/quantization.py` 用平方能量 `E = sum(|c|²)` 验证候选量化规则。PDF 第 9 页式（17）的区间起点缺少步长因子，式（16）给出的比例为原能量除以目标能量。为满足式（21）的余量判决，采用 `E' = Δ × (floor(E / Δ) + q)`，其中比特 0 对应 `q = 0.25`、比特 1 对应 `q = 0.75`，再以 `sqrt(E' / E)` 缩放系数。测试验证了目标能量和比特恢复。全零系数无法靠缩放达到正能量目标，当前模块会报告错误。平方能量定义仍需与前置论文核对。

## FrCT 构造

2023 年论文第 4 页的式（2）重复了式（1）。`src/frct.py` 采用 [2020 年 FrCT 前置论文](https://doi.org/10.1016/j.sigpro.2020.107509)式（9）、（10）的加权 Charlier 递推，以及式（37）、（41）、（42）的交替正负特征空间和分数阶相位。

前置论文表 2 的 Gram–Schmidt 结果与 QR 计算一致，但在矩阵尺寸大于 2 时可见非对称项。为满足后续对称正交投影的前提，本实现对 QR 结果的对称部分做谱分解，将特征值分别投影为 +1 和 −1，再用带列主元的 QR 为各特征空间选择一组基。重根空间内的基依赖这一选择。音频实验采用 `a1 = 0.16`，由表 2 中 `a1 = 0.01 × N` 的示例外推至 `N = 16`。这两项是复现实现的选择，2023 年论文未给出对应的原代码或实验设置。

## 单核 WAV 验证

`src/watermark.py` 接收 44.1 kHz 单声道 PCM16 WAV，每 486 点承载 1 bit，提取只需要带水印文件、位数和相同参数。输入可用容量为 `floor(采样点数 / 486)` 位，未用于嵌入的尾部样本保持原值。全零载体帧和可能溢出的 PCM16 输出会报告错误。

在本目录运行 Python，可用以下代码检查自己的 WAV。测试密钥用于实验复现。

```python
from src.henon import HenonKey
from src.watermark import embed_wav, extract_wav

bits = [0, 1, 1, 0, 1, 1, 0, 0]
key = HenonKey(a=1.4, b=0.3, c=0.2, d=0.4, x0=0.3, y0=0.5)
embed_wav("original.wav", "marked.wav", bits, key)
recovered = extract_wav("marked.wav", len(bits), key)
ber = (recovered != bits).mean()
print(f"BER = {ber:.2%}")
```

使用随机种子 53 的合成 WAV 做首次无攻击验证。SNR 按输入与写盘后重新读出的 PCM16 样本计算。

| 音频 | 错误比特 | BER | SNR |
| --- | ---: | ---: | ---: |
| 双音加低幅噪声 | 0 / 128 | 0% | 58.88 dB |
| 均匀噪声 | 0 / 128 | 0% | 47.81 dB |

当前候选规则对完整 FrCT 向量计算平方能量，并用同一倍数缩放所有系数。酉变换保持全向量能量，逆变换也保留该缩放，因此改变 FrCT 阶数不会改变这条流程的水印结果。两段合成音频在 `alpha = 0` 和 `alpha = 0.2` 下得到相同的 PCM16 样本。[2022 年前置论文](https://doi.org/10.1016/j.eswa.2022.117325)的第 5.1 节也使用平方二范数，但在 FrCT 前将低频向量分为四组，每组单独变换和量化。该流程与 2023 年的逐帧流程有差异。全组平方能量仍有酉不变性，论文所述的阶数效应仍待解释。

### 真实音乐与重建后校准

用 Kimiko Ishizaka 演奏的《Open Goldberg Variations》01 Aria 的 1.05–61.05 秒作为 CC0 替代样本。在 44.1 kHz 单声道 PCM16 下测量，使用随机种子 53 生成 5,444 位水印，固定 `alpha = 0.2`、`delta = 0.2` 和 `a1 = 0.16`。[录音来源及许可](https://archive.org/details/OpenGoldbergVariations)

默认嵌入在逆变换前设定目标能量。重新分析浮点重建帧时，原先的 67 个错误中有 29 个在保留完整 512 点时仍会出现，裁回 486 点再补边时有 67 个。可选的 `embed_wav(..., calibrate=True)` 保持高频细节系数固定，按重建后重新分析的能量选择低频增益。候选区间保留 0.025 个量化步长的余量，候选帧舍入为 PCM16 后再次验证目标比特。如果当前帧已经在有余量的正确区间，可以直接保留。无法使用可行的低频增益时，嵌入会报告帧号。

| 同一段 Aria，无攻击 | 错误比特 | BER | SNR |
| --- | ---: | ---: | ---: |
| 默认嵌入 | 67 / 5,444 | 1.23% | 14.51 dB |
| 加入重建后校准 | 0 / 5,444 | 0% | 17.91 dB |

校准是工程修正，提取仍调用原有的 `extract_wav`。虽然整段 SNR 提升，原先 67 个错误帧合计的平方失真有所增加。

对同一音乐样本做三项鲁棒性初测。高斯白噪声的随机种子为 532，MP3 使用 FFmpeg 和 libmp3lame 编解码，移位在开头补 5 个零并截去尾部 5 点。

| 处理条件 | 默认嵌入 BER | 校准后 BER |
| --- | ---: | ---: |
| 高斯白噪声，30 dB | 1.25% | 0.15% |
| MP3，128 kbps | 18.75% | 45.65% |
| 向右移位 5 个采样点 | 5.99% | 18.15% |

校准改善了此段音乐的无攻击提取和加噪结果，MP3 和移位后的误码上升。

### 多曲目对照

输入使用 44.1 kHz 单声道 PCM16 WAV。按统一的水印种子和密钥比较默认嵌入、0.025 步长余量和 0.20 步长余量。每个输入在同一进程内完成 WAV 嵌入和提取，`--workers` 只并行运行不同实验，正式计时请使用 MPI 入口。MP3 重编码需要安装带 `libmp3lame` 的 FFmpeg。

本次对照使用五首 CC BY 4.0 曲目，每首裁剪 60 秒，转为 44.1 kHz 单声道 PCM16。每首嵌入 5,444 位，表中 BER 为五首的平均值。

| 风格 | 曲目来源 | 裁剪起点 |
| --- | --- | ---: |
| 爵士 | Ignacio Tapia Carmagnani · [Anticipating Gold](https://freemusicarchive.org/music/ignacio-tapia-carmagnani/summer-is-on-its-way/anticipating-gold/) | 0 秒 |
| 流行 | JMHBM · [Afterglow](https://freemusicarchive.org/music/beat-mekanik/euphoria/afterglow-3/) | 0.52 秒 |
| 嘻哈伴奏 | 1000 Handz · [Final Chapter](https://freemusicarchive.org/music/1000-handz/cc-by-free-to-use-melodic-rap-instrumentals-vol-2/final-chapter/) | 0 秒 |
| 摇滚 | Kevin MacLeod · [Take the Lead](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100695) | 0 秒 |
| 电子舞曲 | 1000 Handz · [Dance Dance](https://freemusicarchive.org/music/1000-handz/cc-by-free-to-use-dancehouse-instrumentals/dance-dance/) | 0 秒 |

| 设置 | 无攻击 BER | SNR 范围 | 30 dB 白噪声 BER | 128 kbps MP3 BER | 右移 5 点 BER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认嵌入 | 0.19% | 33.09–47.10 dB | 9.96% | 47.55% | 39.98% |
| 校准余量 0.025 | 0.00% | 36.16–56.89 dB | 28.95% | 50.04% | 44.06% |
| 校准余量 0.20 | 0.00% | 33.41–50.41 dB | 10.45% | 47.42% | 40.10% |

0.20 余量在两种校准设置中保留了较低的加噪和移位误码。2023 年论文表 12 的 128 kbps MP3 BER 为 0%，目前的替代音乐和实现仍与该结果有明显差距。[2023 年论文](https://doi.org/10.1038/s41598-023-45619-w)

#### 准备五首实验音频

从上表的公开曲目页面取得原始 MP3。下载到本地后，用 Python 3.12 和可在终端运行的 `ffmpeg`，从 `algorithms/` 执行。下面是 PowerShell 示例，请将引号内的路径换成自己的文件位置。输出目录需使用新路径。 [原始文件名、许可与历史 SHA-256](five_music_sources.json)

```powershell
python prepare_experiment_audio.py --jazz "test_results/source_audio/Anticipating Gold.mp3" --pop "test_results/source_audio/Afterglow.mp3" --hip "test_results/source_audio/Final Chapter.mp3" --rock "test_results/source_audio/Take the Lead.mp3" --dance "test_results/source_audio/Dance Dance.mp3" --output test_results/prepared_audio
```

脚本按表中的起点生成 `jazz_60s.wav`、`pop_60s.wav`、`hip_60s.wav`、`rock_60s.wav` 和 `dance_60s.wav`。流行曲目的 `-ss 0.52` 在 FFmpeg 输入参数 `-i` 前，沿用历史文件的裁剪方式。每份 WAV 应包含 2,646,000 个采样点。报告 `preparation.json` 记录 FFmpeg 版本，并分别核对原始文件、输出 WAV 和 PCM 采样的 SHA-256。

- `wav_matches_reference` 为 `true` 时，输出 WAV 与历史实验输入逐字节相同。
- 如果 WAV 哈希不同但 `pcm_matches_reference` 为 `true`，表示实验使用的采样逐点一致，文件头等封装信息存在差异。
- 如果 PCM 哈希也不同，可以用这些文件重新测量 BER 和 SNR，并把它们作为一组新的实验结果。若要对照历史输入，先检查原始文件哈希、曲目版本及 FFmpeg 版本。

准备完成后，在同一目录运行批量对照。输入来自 MP3，因此鲁棒性测试中的 MP3 往返是一次新的有损编码。

```powershell
$wav = Get-ChildItem "test_results/prepared_audio/*_60s.wav" | Select-Object -ExpandProperty FullName
python run_experiments.py --workers 2 --output test_results/five_music_run $wav
```

如果使用 Bash，可用通配符选择这五份 WAV。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiments.py \
  --workers 2 --output test_results/five_music_run test_results/prepared_audio/*_60s.wav
```

实验目录包含带水印 WAV 和 `results.json`，记录每种设置的无处理 BER、SNR 和各项处理后的 BER。

### 帧对齐与量化步长对照

`results.json` 记录输入与输出 WAV 的 SHA-256、依赖版本、参数和每项实验的错误位数。脚本默认测试三种校准设置，可用 `--mode` 指定设置，`--alpha 0` 可运行 FrCT 恒等对照，`--delta` 可指定能量量化步长。

MP3 用 FFmpeg 的 libmp3lame 以 128 kbps 重编码。脚本先按现有方法直接盲提取，再用编码前的带水印 WAV 作参考，以归一化互相关估计 ±2,048 个采样点内的偏移。相关系数低于 0.8 或峰值落在搜索边界时，仅保留直接提取结果。移位实验将带水印 WAV 右移 5 点，另用已知偏移回移。对齐前后用同一批完整帧计算 BER。计算 Henon 掩码仍使用原始载荷长度，边缘不完整帧不计分。两项对照分别依赖参考 WAV 和已知位移，盲提取的表现以直接提取 BER 为准。

对五首 60 秒替代样本的 15 份历史水印 WAV 重新施加处理。无攻击 BER、SNR 和直接提取 BER 与原始 CSV 一致。爵士样本的三种校准模式也重新嵌入，所得 WAV 与历史文件逐字节一致。

| 校准设置 | MP3 直接 BER | MP3 对齐后 BER | 右移 5 点直接 BER | 已知位移回移后 BER |
| --- | ---: | ---: | ---: | ---: |
| 默认嵌入 | 47.55% | 47.55% | 39.98% | 0.19% |
| 余量 0.025 | 50.04% | 50.04% | 44.06% | 0.00% |
| 余量 0.20 | 47.42% | 47.42% | 40.10% | 0.00% |

BER 为五首曲目的平均值，每首对齐对照都比较了 5,444 位。15 组 MP3 的估计偏移均为 0。在本次 FFmpeg 编解码条件下，整体帧偏移无法解释高 BER。已知移位回移后，校准组恢复全部位，说明帧边界对当前实现的直接提取有显著影响。

另用平台 8 秒爵士素材的全长载荷（725 位）比较 `alpha=0` 和 `alpha=0.2`。同一校准模式下，两种阶数的输出 WAV SHA-256 相同，三项处理后的 BER 也相同。这与当前实现对整个 FrCT 向量求平方能量并统一缩放的推导一致。从 `algorithms/` 运行以下命令可复查。

```bash
sample=../public/samples/group_53_a053_audio_watermark/input.wav
for alpha in 0 0.2; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiments.py \
    --alpha "$alpha" --output "/tmp/a053-alpha-$alpha" "$sample"
done
```

固定 `alpha=0.2` 和校准余量 0.20，从每首预处理 WAV 中各取第 15–23 秒，比较三个能量量化步长。每段嵌入 725 位，BER 为五段音频直接提取的平均值。

| 步长 Δ | SNR 范围（dB） | 无攻击 BER | 30 dB 白噪声 BER | 128 kbps MP3 BER | 右移 5 点 BER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 33.54–48.31 | 0.00% | 12.83% | 47.42% | 40.94% |
| 0.40 | 28.95–42.52 | 0.00% | 4.91% | 47.70% | 34.21% |
| 0.80 | 24.60–36.76 | 0.00% | 0.69% | 48.08% | 24.61% |

加大步长降低了白噪声和移位下的误码率，同时降低了 SNR。MP3 的平均 BER 未改善，平台继续使用论文所选的 Δ=0.20。这组短片段试验沿用此前的替代曲目，结论适用于本次素材和编码设置。

复跑步长对照时，令 `wav_dir` 指向存有 `jazz_60s.wav`、`pop_60s.wav`、`hip_60s.wav`、`rock_60s.wav`、`dance_60s.wav` 的目录。从 `algorithms/` 执行以下命令。

```bash
clip_dir=$(mktemp -d)
for track in jazz pop hip rock dance; do
  ffmpeg -nostdin -v error -ss 15 -i "$wav_dir/${track}_60s.wav" \
    -t 8 -map_metadata -1 "$clip_dir/${track}_15-23.wav"
done
for delta in 0.2 0.4 0.8; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiments.py \
    --workers 2 --mode margin_0200 --delta "$delta" \
    --output "$clip_dir/delta-$delta" "$clip_dir/"*_15-23.wav
done
```

### 原格式的盲增益与帧偏移补偿

在现有 486 点、五层 DTCWT、FrCT 和每帧一位的格式上，增加可选的提取端补偿。已有水印 WAV 可直接尝试，论文基线与平台默认入口保留原提取方式。本实验沿用本组重建后校准的 WAV。

量化后，两个比特的目标能量分别位于每个区间的 1/4 和 3/4。待测 WAV 的振幅若乘以增益 `g`，低频平方能量会乘以 `g²`。提取端在 0.8–1.2 的增益范围和指定的采样偏移范围内搜索，让补偿后的能量尽量靠近任一量化中心。两个中心在评分中等价，因此拟合不需要原始音频、载荷比特或同步字。评分低于 0.35 时报告无法可靠补偿。发生移位时，边缘被截断的帧无法恢复，结果中的 `first_bit` 标明首个完整帧的零基比特索引。

从 `algorithms/` 执行，输入为解码后的 44.1 kHz 单声道 PCM16 WAV，`--bits` 需和嵌入时的载荷长度一致。默认步长为 0.20、偏移搜索范围为 ±12 点。步长变更后需与嵌入端保持一致。可将偏移搜索上限扩大到 64 点。

```bash
python -m src.compensated_extract decoded.wav --bits 5444 --delta 0.2 --max-shift 12
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiments.py \
  --mode margin_0200 --delta 0.2 --blind-shift 12 --output ./blind-check input.wav
```

对五首 60 秒曲目的同一批已嵌入 WAV 进行重测，步长及校准余量均为 0.20。用于诊断的参考振幅拟合为 0.94956–0.94999，盲估计为 0.94955–0.95030。这批 FFmpeg/libmp3lame 输出约有 5% 的振幅衰减。

| 处理 | 直接提取 BER | 盲补偿 BER | 说明 |
| --- | ---: | ---: | --- |
| 无处理 | 0.00% | 0.00% | 27,220 位 |
| 128 kbps MP3 | 47.42% | 11.20% | 27,220 位，补偿后仍有 3,050 位错误 |
| 右移 5 点 | 40.10% | 0.00% | 27,220 位，五段均盲估为 +5 点 |
| 左移 5 点 | 40.85% | 0.00% | 27,215 个完整比特，每段起始帧受截断 |
| 128 kbps MP3 后右移 50 点 | 46.71% | 11.20% | 27,220 位，搜索范围 ±64，五段均估为 +50 点 |
| 统一乘以 0.87 的振幅增益 | 47.33% | 0.00% | 27,220 位，拟合接近 0.87 |

同一批替代曲目的第 15–23 秒另行用不同步长嵌入，每段载荷为 725 位。下表的 MP3 平均 BER 仅按补偿评分达标的片段统计，并单列未出结果的片段。

| 步长 Δ | SNR 范围（dB） | MP3 补偿后平均 BER | 出结果的片段 |
| --- | ---: | ---: | ---: |
| 0.20 | 33.54–48.31 | 5.34% | 4/5 |
| 0.40 | 28.95–42.52 | 1.62% | 4/5 |
| 0.80 | 24.60–36.76 | 2.95% | 5/5 |

增大步长降低了本次短片段实验的部分误码，同时降低 SNR。0.80 仍有一段的 MP3 BER 为 12.55%。0.20 和 0.40 在加噪或短片段上也出现了低评分拒绝。补偿能处理统一增益与小幅固定偏移，其余编码失真仍可能跨越量化边界。当前实验范围为这些替代曲目与该 FFmpeg 设置。 [逐曲目数据](results/a053-blind-compensation.json)

### 剩余误码与半区中心对照

继续使用原水印格式和盲补偿提取器。诊断脚本可逐帧记录压缩前、解码后和补偿后的能量，记录能量到目标判决边界的有符号距离，以及该位是否读错。诊断使用原音频和已知载荷计算误码，盲提取本身只接收待测 WAV。 [诊断代码](run_compensation_study.py)

五首 60 秒样本共比较 27,220 位。按每首曲目的原音频帧 RMS 分类，先将最低四分之一分为安静帧，再将其余帧中达到 RMS 变化量上四分位阈值的帧标为快速变化帧。相邻帧 RMS 变化是对声音突变的近似测量。

| 按源音频 RMS 分组 | 帧数 | 错误位数 | BER |
| --- | ---: | ---: | ---: |
| 安静帧 | 6,805 | 31 | 0.46% |
| 快速变化帧 | 4,878 | 896 | 18.37% |
| 其余帧 | 15,537 | 2,123 | 13.66% |

另按每首嵌入后 WAV 的低频平方能量四等分。最低一组 BER 为 0.73%，最高一组为 29.30%，最高一组包含 1,994/3,050 个错误（65.38%）。这些错误在嵌入后同样留有约 0.04 的典型余量。结果表明，高能量帧是定位剩余误码的优先对象。

#### 两种量化余量与新素材

固定量化步长 Δ=0.20。对同一片段和载荷比较原校准余量 0.20 与新增的半区中心模式 `calibration_margin=0.25`。中心模式在 PCM16 取整后重新验证，到目标中心的误差不得超过步长的 1%。12 个片段均完成嵌入并在无处理时零误码。中心模式把典型判决余量从约 0.040 提高到约 0.050，12 个片段的 SNR 中位数由 22.15 降至 21.43 dB。

对照素材包括之前五首替代曲目的第 15–23 秒、*Aria* 以 4、28、47 秒为起点的三个 8 秒片段，以及四段首次纳入本项实验的 LibriSpeech 朗读。朗读素材转为 44.1 kHz 单声道 PCM16，每段至多 8 秒。使用的片段 ID 为 `1272-128104-0000`、`1272-135031-0000`、`1272-141231-0000`、`1272-141231-0025`。 [Aria 录音](https://archive.org/details/OpenGoldbergVariations) · [LibriSpeech 来源与许可](https://www.openslr.org/12) · [朗读文件镜像](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)

| MP3 编码 | 原余量 0.20 | 半区中心 |
| --- | ---: | ---: |
| libmp3lame 128 kbps | 159/7,477 位错误（2.13%），1/12 片段被拒绝 | 153/7,477 位错误（2.05%），1/12 被拒绝 |
| libmp3lame 64 kbps | 295/4,577 位错误（6.45%），5/12 被拒绝 | 235/4,577 位错误（5.13%），5/12 被拒绝 |
| libshine 128 kbps | 12/12 被拒绝 | 12/12 被拒绝 |

BER 只统计实际输出的比特。LAME 128 kbps 在七段古典和新语音中全部给出结果，原余量为 4/4,577 位错误，中心模式为 9/4,577 位错误。64 kbps 下返回结果的七段也是这些古典和语音，五段既有音乐都因拟合评分低被拒绝。中心模式对 128 kbps 的平均改善很小，在新素材上还有退步，因此保留原校准余量为默认设置。

本次 libshine 128 kbps 输出相对参考 WAV 均延迟 528 个采样点并少了尾部数据，超过默认盲搜索的 ±12 点。这批文件均因完整帧容量不足被拒绝。在允许使用参考音频的诊断中，对齐并补偿幅度后，原余量的完整帧 BER 为 365/8,177 位（4.46%）。该数字只用于区别时延、截断与剩余失真。

针对这批 libshine 输出又做了一次受控对照。编码前在尾部补 2,048 个零样本，解码后裁掉开头实测的 528 点，再按原长度截取。古典和语音样例各恢复 725/725 位，两种嵌入模式结果相同。舞曲虽然保住了全部帧，仍因拟合评分不足被拒绝。此预处理依赖已经测得的编解码器延迟，适用于本次受控配置。

从 `algorithms/` 运行以下命令。将变量设为实际 WAV 目录，输出目录需使用新路径。每个逐帧 CSV 对应一份录音、一个嵌入模式和一个编码设置。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_compensation_study.py \
  --workers 2 --marked-dir "$wav_dir/experiment" --encoding lame_128 --frames-csv \
  --output ./frame-study "$wav_dir/"*_60s.wav

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_compensation_study.py \
  --workers 2 --output ./encoder-study "$clips_dir/"*.wav
```

[逐曲目汇总](results/a053-compensation-followup.json)

### 增益细化与编码器延迟先验

保留原水印和原盲补偿模式。可选的 `--refine-gain` 在盲估增益的 ±0.0015 内，用最多 8,192 个完整帧重新打分。五首 60 秒样本经 LAME 128 kbps 往返后，总误码从 3,050/27,220 位（11.20%）降为 2,867/27,220 位（10.53%）。低频能量最高的四分之一帧从 1,994/6,805 位（29.30%）降为 1,828/6,805 位（26.86%）。改善主要来自嘻哈样本，舞曲多错 9 位。短片段的 LAME 128 kbps 只少错 4 位，64 kbps 反而多错 9 位，因此细化保持为可选项。

libshine 模式存在 528 点前置延迟。没有延迟先验的 ±640 点搜索虽能对齐 DTCWT 帧，但 12 段中有 7 段选成 +42 或 −444 点。这两个偏移分别与 +528 相差 1 或 2 个水印帧。量化中心评分对编码位值不敏感，因而无法用它区分相差整帧的起点。即使另留一组帧验证评分，错误起点的 BER 仍接近 50%。

使用这次 FFmpeg/libshine 配置测得的 528 点作先验，并只在其附近 ±12 点搜索时，12 段中 11 段得到结果。所有成功片段均估计为 +528 点，输出的 7,454 位中错 100 位（1.34%）；舞曲仍未通过评分。11 段共损失 23 个尾帧，尾帧和被拒绝片段均未计入 BER。该方式直接处理现有解码 WAV，无需重编码或补零，但要求编解码延迟已有可信估计。

```bash
python -m src.compensated_extract decoded.wav --bits 5444 --refine-gain
python -m src.compensated_extract shine.wav --bits 725 --lag-hint 528 --max-shift 12 --max-tail-loss 4
```

`--bits` 指原始载荷总位数，用于重建 Henon 掩码。结果通过 `missing_prefix_bits` 和 `missing_tail_bits` 显示缺失位数，`bits` 仅含完整帧。如果想复跑编码器对照，从 `algorithms/` 执行以下命令，输入应为预处理的 44.1 kHz 单声道 PCM16 WAV。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_compensation_study.py \
  --profile margin_0200 --decoder refined --decoder shine_delay \
  --output ./decoder-study "$clips_dir/"*.wav
```

[逐曲目数据和宽搜索对照](results/a053-compensation-refinement.json)

### 批量提取计时

DTCWT 提取按最多 128 帧一批计算低频系数，各帧仍独立量化判决。取同一份 60 秒爵士水印 WAV，对比逐帧和批处理两种实现。在 OpenBLAS 与 OpenMP 各限 1 线程时，预解码 WAV，计量 5,444 帧的提取核心进程 CPU 时间。每种实现各跑 3 次，时间中位数由 16.03 秒降至 0.287 秒，约 56 倍，恢复比特逐位相同。此计时不含 WAV I/O、嵌入和 MPI 通讯。平台 8 秒素材另用 Open MPI 5.0.7 验证 1 和 2 进程，两次均恢复 725/725 位，WAV 的 SHA-256 相同。

[对齐对照、FrCT 消融、步长扫描与提取计时的原始记录](results/a053-reproduction-diagnostics.json)。

### MPI 实验

以下 MPI 计时记录于批量提取改动之前。

在已有 Open MPI 的 CPU 机上启用 Python 虚拟环境，并安装 MPI 绑定：

```bash
python -m pip install -r requirements.txt -r requirements-mpi.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 mpirun -np 4 \
  python -m src.mpi_watermark path/to/source.wav \
  --calibration-margin 0.20 --output-wav /tmp/a053-mpi-4.wav
```

所有进程共用同一水印序列，主进程先生成完整 Henon 掩码，再分发连续帧和对应比特。各进程使用与串行实现相同的帧处理函数。计时包含 MPI 分发和收集，WAV 读写在计时区间外。程序输出嵌入与提取耗时、无攻击 BER 和输出 WAV 的 SHA-256。比较不同进程数前，先核对哈希和误码结果一致。省略 `--calibration-margin` 可测默认嵌入。

在 CPU 配额为 4 核的 Codex 云实例上，使用 Open MPI 5.0.7 对 60 秒爵士片段做了单次计时，校准余量为 0.20。

| MPI 进程数 | 嵌入耗时 | 提取耗时 | 嵌入加速比 | 提取加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36.84 s | 9.22 s | 1.00× | 1.00× |
| 2 | 20.32 s | 5.06 s | 1.81× | 1.82× |
| 4 | 10.69 s | 2.74 s | 3.45× | 3.37× |

三次运行都恢复了 5,444 位，输出 WAV 也与串行校准版本逐字节一致。

#### 华为云 ECS 重复计时

在同一台 4 vCPU 的华为云 ECS（Ubuntu 24.04.4 LTS、Python 3.12.3、mpi4py 4.1.1）使用 *Anticipating Gold* 的 0–60 秒片段。输入为 44.1 kHz 单声道 PCM16 WAV，校准余量取 0.20。Open MPI 使用 `--use-hwthread-cpus --map-by hwthread --bind-to hwthread` 将进程映射并绑定到逻辑 CPU。OpenBLAS 和 OpenMP 均限制为单线程。三轮顺序分别为 1→2→4、2→4→1 和 4→1→2。

耗时取各进程数三次运行的中位数。加速比为同一 ECS 上的 1 进程中位耗时除以对应进程数的中位耗时。ETIR 为相对于该基线的耗时减少百分比。

| MPI 进程数 | 嵌入中位耗时 | 嵌入加速比 | 嵌入 ETIR | 提取中位耗时 | 提取加速比 | 提取 ETIR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 54.38 s | 1.00× | 0.00% | 14.27 s | 1.00× | 0.00% |
| 2 | 27.43 s | 1.98× | 49.55% | 7.29 s | 1.96× | 48.90% |
| 4 | 14.15 s | 3.84× | 73.98% | 3.79 s | 3.77× | 73.47% |

9 次运行的无攻击 BER 均为 0%，每次提取 5,444 位，输出 WAV 的 SHA-256 一致。华为云 8、16 进程仍待测量。

## 平台接入

按[根目录 README](../README.md#6-启动与运行)启动前端和 FastAPI 服务后，打开 `/#/methods/group_53_a053_audio_watermark`。网页运行平方能量嵌入与盲提取，嵌入启用 PCM16 重建后校准，余量为 0.20。 [方法配置](../public/methods/group_53_a053_audio_watermark.json)

接口为 `http://127.0.0.1:8000/process`。请求使用 `POST multipart/form-data`，包含 `audio` 文件、方法 ID `group_53_a053_audio_watermark`、JSON 字符串 `parameters`。可在 `http://127.0.0.1:8000/docs` 查看接口。

| 操作 | 参数示例 |
| --- | --- |
| 嵌入 | `{"mode":"embed","watermark":"A053"}` |
| 提取 | `{"mode":"extract","bit_count":32}` |

响应的 `artifacts` 提供 WAV 和 JSON 的下载入口。结果保留一小时，同一服务一次处理一个请求。平台需发送 44.1 kHz 单声道 PCM16 WAV，单文件最多 6 MiB。响应格式和跨域约定见[算法接入规范](../docs/算法接入规范.md)。

原格式的盲补偿及 L2 范数候选通过命令行复跑，详见[论文复现核查](PAPER_REPRODUCTION.md#复跑)。
