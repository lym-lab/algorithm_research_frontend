\# AGENTS.md — 语音匿名化大作业（公开替代方案版）



\## 项目目标

复现论文 "Distinguishable Speaker Anonymization Based on Formant and Fundamental Frequency Scaling" 的核心匿名化策略：

PRAAT 提取 Formant/F0 → 按 α 缩放 → 用公开声码器重建语音。

\*\*不训练任何模型，不使用需要邮件申请的资源。\*\*



\## 核心约束

1\. VoicePrivacy 2022 官方模型需邮件密码，本方案不使用。

2\. 替代方案：PRAAT + pyworld/librosa + 公开 HiFi-GAN 声码器。

3\. 报告必须明确写出“声学模型和声码器使用公开替代品，Formant/F0 缩放策略为核心复现内容”。

4\. 所有中文注释。



\## 任务清单



\### 任务 1：环境

requirements.txt:

\- praat-parselmouth

\- pyworld

\- librosa

\- torch, torchaudio

\- fastapi, uvicorn, python-multipart

\- numpy, scipy, soundfile



\### 任务 2：核心模块 `anonymize.py`

实现 `anonymize\_audio(input\_path, output\_path, alpha=0.3, gender="male")`：

1\. parselmouth 读取音频，提取 F0（男性 pitch\_floor=75, ceiling=300；女性 100-500）。

2\. 提取 F1-F5 Formant 轨迹。

3\. \*\*核心缩放\*\*：对所有 F0 值 × alpha；对所有 Formant 值 × alpha。

4\. \*\*重建策略（公开替代）\*\*：

&#x20;  - 用 pyworld 提取原始音频的频谱包络和非周期成分。

&#x20;  - 将缩放后的 F0 轨迹和 Formant 缩放系数映射到频谱包络的频率轴偏移。

&#x20;  - 用 pyworld.synthesize 合成新波形。

&#x20;  - 可选：用公开 HiFi-GAN 声码器做后处理增强（如果 torchaudio 有可用模型）。

5\. 保存 wav。



\### 任务 3：FastAPI `app.py`

\- POST /anonymize，接收音频 + alpha + gender，返回 wav。

\- port=8080。

\- GET /health。



\### 任务 4：前端接入

public/methods/speaker\_anonymization.json，参数 alpha（0.1-0.5，默认0.3）、gender。

样例音频放 public/samples/speaker\_anonymization/。



\### 任务 5：实验对比 `experiment\_compare.py`

对比 α=1.0（原始）和 α=0.3：

\- F0 均值/标准差变化

\- F1-F3 均值变化

\- 输出对比表格到控制台



\### 任务 6：Dockerfile

基于 python:3.10-slim，安装依赖，暴露 8080。



\### 任务 7：README

写明完整链路、替代方案说明、局限（未复现论文声学模型的完整网络结构）。

