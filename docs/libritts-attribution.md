# LibriTTS 录音来源

录音是 OpenSLR SLR60 LibriTTS `dev-clean` 的少量真人英文朗读节选，使用 CC BY 4.0 许可。语料由 Heiga Zen、Viet Dang、Rob Clark、Yu Zhang、Ron J. Weiss、Ye Jia、Zhifeng Chen 和 Yonghui Wu 整理，原始朗读来自 LibriVox。每段录音的语料说话人编号、章节、语句 ID、归档路径和 SHA-256 见同目录 `manifest.csv`。下载与选样信息见 `dataset.json`。

项目从官方归档提取符合时长的录音，原格式已符合 24 kHz 单声道 PCM16 的录音按原字节保留。水印 WAV 示例由项目修改，用于波形、频谱和提取对照。可用 `source_sha256` 与 `pcm_sha256` 核对预处理输入输出。

- [OpenSLR SLR60 语料及许可](https://www.openslr.org/60/)
- [CC BY 4.0 许可文本](https://creativecommons.org/licenses/by/4.0/)
- [Zen et al., Interspeech 2019, DOI 10.21437/Interspeech.2019-2441](https://www.isca-archive.org/interspeech_2019/zen19_interspeech.html)
