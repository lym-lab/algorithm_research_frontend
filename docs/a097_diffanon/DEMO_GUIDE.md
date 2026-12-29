# 答辩与演示指南

本项目的演示分为“基础复现、层级控制、泄露溯源、长对话”四组。推荐总时长为 3–5 分钟。

## 1. 基础复现

目录：`synthetic_demo/anonymous/`

按顺序播放：

1. `source_spk00.wav`：原始合成输入；
2. `codec_only_spk00.wav`：只经过 codec，说明前端重建基线；
3. `anon_spk00_spk01_w0.wav`：不重新注入跨词节奏；
4. `anon_spk00_spk01_w1.wav`：加入更强跨词节奏条件。

讲解重点：同一个源语音、同一个伪身份、同一个随机种子下，只修改 guidance，输出波形会发生可重复变化；`codec_only` 用于区分 codec 失真和扩散生成影响。

## 2. 音素/词级层级控制

目录：`examples/hierarchy/anonymous/`

播放：

- `anon_spk00_spk01_w0.wav`
- `anon_spk00_spk01_w1.wav`

配合 `assets/figures/hierarchy_extension.png`。

讲解重点：语言结构始终保留；词内 MPM 轮廓和跨词时长/停顿进入不同条件流，分别由 `within_guidance` 和 `rhythm_guidance` 控制。

## 3. 韵律泄露溯源

目录：`examples/leakage/`

播放：

1. `source_spk00_utt000.wav`
2. `anonymized_matched.wav`
3. `anonymized_gated.wav`

同步展示：

- `assets/figures/leakage_attribution.png`
- `examples/leakage/wav_report.json`

该示例中，F0 基频水平贡献约 54.3%，能量斜率约 25.7%，能量水平约 8.2%，前置停顿约 4.9%。系统定位高风险时间区间后，对对应 MPM 条件进行软衰减。

讲解重点：扩展的价值不是“声音又变了一次”，而是能够指出哪类韵律和哪个时间段最可能支持身份识别，并把解释结果反馈给控制器。

## 4. 长对话匿名化

目录：`examples/dialogue/`

播放：

1. `conversation.wav`
2. `anonymized_context_chunked_v3.wav`

同步展示 `assets/figures/dialogue_timing.png`。

实验包含 4 个源说话人、8 个话轮和 17 个生成分块。同一源说话人在全对话中保持稳定伪身份。控制后：

- 说话人间话轮时长离散度从 0.16056 降至 0.04909；
- 应答间隔离散度从 0.64470 降至 0；
- 换人间隔统一到约 0.52 秒。

讲解重点：系统处理的不只是单句声纹，还包括跨话轮的个人时序习惯。

## 5. 推荐现场话术

> 本项目先复现 DiffAnon 的语义、韵律和身份条件扩散主链路，再分别从细粒度控制、风险解释和长对话三个方向扩展。基础 WAV 证明完整链路和控制变量能够运行；归因报告说明系统可以定位高风险韵律；对话前后对比则展示了稳定伪身份和跨话轮时序重构。

合成语料结果用于展示机制和工程闭环。若开展正式研究评测，应在真实语音上补充独立 ASV EER/链接率、ASR WER、韵律效用和主观听测。

