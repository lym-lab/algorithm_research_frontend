# 论文实验数据库

论文第 4 节使用了 **4 个数据库**：两个音乐数据库和两个语音数据库。下面的信息依据本项目的论文材料 [`paper.md`](../paper.md) 第 4 节整理；未在论文中明确的细节不作推断。

| 数据库 | 类型 | 论文给出的规模/选取 | 采样率 | 量化 | 论文中的用途 |
| --- | --- | --- | ---: | ---: | --- |
| Unified Speech and Audio (USAC) | 音乐 | 5 个音乐文件 | 48 kHz | 16 bit | 音乐水印不可感知性与鲁棒性评估；论文表格包含多种载荷和信号处理攻击。 |
| Audio Steganalysis Dataset | 音乐 | 文件时长 10 s；选择 40 个文件进行水印 | 44.1 kHz | 16 bit | 音乐水印不可感知性与鲁棒性评估。 |
| NOIZEUS | 语音 | 30 段语音：15 名男性、15 名女性 | 8 kHz | 16 bit | 语音水印不可感知性、PESQ 和鲁棒性评估。 |
| TIMIT Acoustic-Phonetic Continuous Speech Corpus | 语音 | 6,300 个话语、630 名说话者、8 个美式英语方言区；每人 10 句。论文随机选取 40 个话语进行评估。 | 16 kHz | 16 bit | 语音水印不可感知性、PESQ 和鲁棒性评估。 |

## 获取入口

| 数据库 | 官方/发布方入口 | 获取方式与注意事项 |
| --- | --- | --- |
| USAC | [VoiceAge AMR-WB audio samples](https://www.voiceage.com/Audio-Samples-AMR-WB.html) | 在音乐样本表中选 `Chorus`、`Classical`、`Jazz`、`Pop1`、`Pop2` 的 **Orig** 文件。不要选 AMR-WB 编码后不同码率的文件。论文使用的是 48 kHz、16-bit 原始音乐样本；下载后应核对格式。 |
| Audio Steganalysis Dataset | [IEEE DataPort dataset page](https://ieee-dataport.org/documents/audio-steganalysis-dataset)；[DOI 10.21227/rab0-vf56](https://doi.org/10.21227/rab0-vf56) | 创建/登录 IEEE DataPort 账号后，在 Dataset Files 选择下载规模。发布页提供约 1,000、5,000、10,000 个 WAV 的包，体积约 1.58、7.88、15.65 GB；论文实验从 10 秒、44.1 kHz、16-bit 文件中选取 40 个。DataCite 元数据列出 CC BY 4.0 权利信息，下载时仍请核对当前页面条款。 |
| NOIZEUS | [UT Dallas NOIZEUS 页面](https://ecs.utdallas.edu/loizou/speech/noizeus/)；[干净语音 ZIP](https://ecs.utdallas.edu/loizou/speech/noizeus/clean.zip) | 官方页面说明语料可免费供研究使用，并提供 clean WAV 及多种噪声类型/SNR 的 WAV 压缩包。需要噪声版本时，从该页面按噪声类型和 SNR 下载。请引用该页面要求引用的 Hu & Loizou (2007) 论文。 |
| TIMIT | [LDC93S1 catalog](https://catalog.ldc.upenn.edu/LDC93S1)；[LDC 获取流程](https://www.ldc.upenn.edu/language-resources/data/obtaining) | 通过 Linguistic Data Consortium（LDC）目录注册/登录、接受语料对应许可并下单。多数 LDC 语料向非会员提供研究用途授权且可能收取许可费用；具体资格、协议、价格和交付方式以目录页及结账页面为准。 |

### NOIZEUS 资料差异

论文材料将 NOIZEUS 描述为 15 名男性和 15 名女性；NOIZEUS 官方说明则称 30 个 IEEE 句子由 3 名男性和 3 名女性录制。两种描述的统计口径不一致。下载和记录数据时应以官方语料说明及实际文件清单为准，并将这一差异保留在复现记录中。

### 本地 USAC 替代样本

用户根据 VoiceAge 页面选择 Music 分类的 `Chorus`、`Classical`、`Jazz`、`Pop1`、`Pop2` 的 Stereo/Orig 版本，存放于 [`data/raw/Audio-Samples-AMR-WB/`](../data/raw/Audio-Samples-AMR-WB/)。本地五个文件经检查均为 48 kHz、16 位 PCM **单声道** WAV，无法仅凭本地文件确认声道转换发生在哪一步，也不能确认与论文实际文件完全一致。将其作为 USAC 的本地替代样本；文件时长和 SHA-256 保留在音乐质量评估来源记录中。数据来源、权限与分发须遵守发布方条款。

## 水印载荷

论文选取两张不同尺寸的二值图像作为水印：

- 音乐数据库：`30 × 30` 位图。
- 语音数据库：`10 × 12` 位图。

论文按每帧 12 个非对角矩阵位置嵌入比特，并在宿主音频中重复嵌入水印。不同数据库、采样率、帧长和载荷条件应分别记录，不要将其 BER 或感知质量值直接混为同一实验结果。

## 复现实务

1. 论文没有将数据文件随文章提供；请从相应合法来源获取，并遵守数据集许可和使用约定。
2. 将原始文件放到 `data/raw/`，保持原始数据不被覆盖；在实验记录中保存来源、文件名、采样率、位深和校验值。
3. 主实验入口当前一次处理一个 WAV 文件。目录级批处理需逐文件调用，或另行编写批处理入口。
4. 语音模式会根据 ZCC/STE 选取浊音帧。论文的语音实验使用 16 ms 帧：8 kHz 的 NOIZEUS 使用 128 样本，16 kHz 的 TIMIT 使用 256 样本。
5. 数据集版本、具体 WAV 子集或预处理方式若与论文描述不一致，应在结果中明确标记，不应声称完全复现论文数据设置。

## 论文引用位置

`paper.md` 的参考文献中，USAC、Audio Steganalysis、NOIZEUS 和 TIMIT 分别列为参考文献 [41]、[44]、[16] 和 [11]。该 Markdown 保留了论文提供的原始来源信息。
