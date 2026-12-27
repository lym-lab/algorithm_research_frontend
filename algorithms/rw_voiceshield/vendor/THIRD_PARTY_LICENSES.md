# RW-VoiceShield 第三方代码来源与许可证

| 上游项目 | 本项目中的位置和用途 | 上游代码许可证 |
| --- | --- | --- |
| [FreeVC](https://github.com/OlaWod/FreeVC) | [FreeVC/](FreeVC/) 提供语音转换模型和说话人编码器，用于生成保护前后的克隆语音。 | [MIT](https://github.com/OlaWod/FreeVC/blob/HEAD/LICENSE) |
| [Microsoft WavLM（UniLM）](https://github.com/microsoft/unilm/tree/master/wavlm) | [FreeVC/wavlm/](FreeVC/wavlm/) 提取内容音频的语音特征。 | [MIT](https://github.com/microsoft/unilm/blob/master/LICENSE) |
| [Wave-U-Net（PyTorch）](https://github.com/f90/Wave-U-Net-Pytorch) | [model/](model/) 提供保护扰动生成器使用的时域网络结构。 | [MIT](https://github.com/f90/Wave-U-Net-Pytorch/blob/HEAD/LICENSE) |
| [SpeechBrain](https://github.com/speechbrain/speechbrain) | 通过 [requirements.txt](../requirements.txt) 安装，由 [engine.py](../engine.py) 调用 ECAPA-TDNN 评估说话人相似度。 | [Apache-2.0](https://github.com/speechbrain/speechbrain/blob/HEAD/LICENSE) |

以上许可适用于相应项目的代码。分发时请保留上游版权声明及许可文本。预训练权重和样例语料的使用条件以各自发布方的说明为准。
