# 第三方来源与本组适配

- EASY 论文：Jixun Yao et al., Interspeech 2025, DOI 10.21437/Interspeech.2025-194。`native_easy/easy_repro` 是本组按论文编写的独立实现，不是作者官方代码，不宣称完全复现论文指标。
- FACodec：NaturalSpeech 3，代码来自 Amphion 的 `models/codec/ns3_codec`，通过 https://github.com/lifeiteng/naturalspeech3_facodec 分发。保留 `third_party/ns3_codec` 文件头与 MIT 许可，见 `third_party/LICENSE-Amphion.txt`。本地原始源码归档 SHA256 为 c61af02ca2eaefab7419a6df4ff860d6572de033bb23206e861f4b6acaa45b7c；公开预训练权重见 https://huggingface.co/Amphion/naturalspeech3_facodec 。
- emotion2vec：https://github.com/ddlBoJack/emotion2vec ，历史源码参考提交 a0e606c668227ab0c01527e196a4acc42b1efad9。本组离线适配仅保留特征提取模块，移除模型注册和下载流程；保留原 FunASR、Facebook 等文件头及 MIT 声明，见 `third_party/LICENSE-FunASR.txt`。教师权重见 https://huggingface.co/emotion2vec/emotion2vec_base 。
- 本组 `model_parts.py` 从历史训练代码提取门控、轮廓、残差预测定义，`inference.py` 和 `server.py` 是新整理的独立推理与平台适配；不依赖原机器的路径、SSH配置或账户。
- 展示样例来自 LibriSpeech，采用 CC BY 4.0。具体语句、来源和变换说明见 `public/samples/group_a088_easy/ATTRIBUTION.md`。未发布 IEMOCAP 音频或说话人均值向量。

预训练和本组训练权重均不提交至课程仓库。`weights-manifest.json` 固定各项资产摘要。复现实验指标需原始数据清单及对应评测协议，调用此演示接口不会自动重算论文主表。
