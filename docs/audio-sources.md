# 真人朗读样例来源

三段语音均来自 [LibriSpeech SLR12](https://www.openslr.org/12/)，经 librosa 示例数据集提供，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本科课程项目使用的音频从 Ogg 解码为 24 kHz、单声道、PCM16 WAV。演示输出在转换后的第一段录音中嵌入水印，属于修改版。其他音频用于本地复现实验。

| WAV 文件 | 录音及朗读者 | 来源 |
| --- | --- | --- |
| `input.wav` 与 `watermarked.wav` | *The Ashiel Mystery*，第 2 章，Garth Comira | [Ogg](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/5703-47212-0000.ogg) · [署名](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/5703-47212-0000.txt) |
| `age_of_chivalry.wav` | *The Age of Chivalry*，第 18 章，Anders Lankford | [Ogg](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/3436-172162-0000.ogg) · [署名](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/3436-172162-0000.txt) |
| `sense_and_sensibility.wav` | *Sense and Sensibility*，第 18 章，Heather Barnett | [Ogg](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/198-209-0000.ogg) · [署名](https://github.com/librosa/data/blob/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio/198-209-0000.txt) |

下载对应 Ogg 后可使用 `ffmpeg -i source.ogg -ac 1 -ar 24000 -c:a pcm_s16le output.wav` 进行转换。librosa 也提供 [哈希清单](https://github.com/librosa/librosa/blob/main/librosa/util/example_data/registry.txt)。

## 正式 Stage2 短样例

stage2-demo-input.wav 是上表 input.wav 的前 2 秒，保留相同 CC BY 4.0 署名。stage2-demo-output.wav 是固定 A 源码和正式 Stage2 权重实际处理的修改版。8 位 10100101、seed 42、fixed，预测 11110101，BER 25%，完整恢复失败。来源、朗读者及许可与上表一致。两文件用于展示真实失败样本。
