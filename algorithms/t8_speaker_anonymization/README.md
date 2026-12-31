# t8_speaker_anonymization · T8 语音匿名化推理引擎（HLTCOE/JHU，VPC 2024 复现）

> 在提交仓库里的位置：`algorithms/t8_speaker_anonymization/`。方法 ID 与前端配置 `public/methods/t8_speaker_anonymization.json` 一致。
>
> 权重不进 Git，需要放到本目录的 `models/`，清单见 [docs/weights.md](../../docs/weights.md)。


本目录是 `algorithms/server/server_app.py` 的 T8 后端，推理代码自包含（不依赖其他工作区）；权重不进 Git，按 [docs/weights.md](../../docs/weights.md) 放到本目录的 `models/`。
前端方法 ID：`t8_speaker_anonymization`，接口 `POST /process_t8`。

## 支持的 6 条链路（参数 `system`）

| system | 说明 | 本地实测 WER / lazy EER（libri-test 1,496 句） |
|---|---|---|
| `admix`（默认） | T8-5 Random Admixture p=0.4：按 seed 约 40% 走 Whisper-VITS、60% 走 kNN-VC | 4.121% / 48.71% |
| `knn` | T8-2 kNN-VC：WavLM-Large 第 6 层特征逐帧 kNN（k=4，245 人 LibriTTS 目标池）→ prematch HiFi-GAN | 4.443% / 45.94% |
| `tts` | T8-1 Whisper-VITS：faster-whisper medium.en 转写 → Piper LibriTTS（904 音色）合成 | 3.767% / 50.82% |
| `conv_base` | 自训 WavLMConv base（ID5） | 3.285% / 38.71% |
| `conv_adv` | 自训 WavLMConv + Adv（ID6） | 3.650% / 43.22% |
| `conv_adv_disc` | 自训 WavLMConv + Adv + Discrete（ID8） | 4.015% / 41.64% |

EER 为 lazy `asv_orig` 口径，不是论文官方重训 `ASV_eval_anon` 的半知情 EER，不能直接和论文数值比；
kNN 参考池为 LibriTTS 245 人（每人约 40 s），论文用 VoxCeleb 5 分钟级。

## 与论文的差异（推理时）

- T8 论文里目标说话人与 Admixture 分支按每句 utt id 的 md5 随机抽；上传文件没有 utt id，
  本服务用 `seed` 代替：kNN/conv 由 seed 在 245 人池里选目标；TTS 由 seed 在 904 音色里选；
  Admixture 由 seed 的 `rng.random() < 0.4` 决定分支。同输入同 seed 结果可复现。
- 输入音频自动转 16 kHz 单声道；输出统一 −16 dB 响度归一化、16 kHz PCM_16 wav。

## 文件

```
engine.py                推理引擎（懒加载 WavLM / HiFi-GAN / 参考池 / Whisper / Piper / WavLMConv）
conv_model.py            自训 WavLMConv 结构（enc4/dec6 d512，FastSpeech2 风格自注意力解码器）
third_party/knn-vc/      kNN-VC 官方代码（WavLM、prematch HiFi-GAN、matcher）
models/
  wavlm-large-hf/        WavLM-Large 权重（HF 映射到 kNN-VC 实现）
  prematch_g_02500000.pt prematch HiFi-GAN 声码器
  ref_feats/             245 位 LibriTTS 目标说话人参考特征（*.pt）
  knn_refs.json          参考池清单（用于筛出 245 位有效说话人）
  piper_libritts/        Piper LibriTTS 904 音色 VITS
  faster-whisper-medium.en/  Whisper medium.en（faster-whisper 格式）
  conv/                  conv_base.pt / conv_adv.pt / conv_adv_disc.pt
```

## 依赖

Python 环境与 F0 成品共用（见 `algorithms/group_lcxzhy_f0_anonymization/requirements.txt`）：torch、torchaudio、
soundfile、scipy、faster-whisper、piper-tts、speechbrain（ECAPA 不参与 T8 推理）。
首次请求才加载模型（GPU 约 5 秒）；CPU 也能跑但慢很多。
