# 第A088组：EASY情绪保持语音匿名化复现与改进

## 1. 小组与项目

| 信息 | 本组内容 |
| --- | --- |
| 组号 | A088 |
| 选题 | EASY情绪保持语音匿名化复现与改进 |
| 成员1 | 邓鉴洋，1120241554，负责论文复现 |
| 成员2 | 周塬森，1120240602，GitHub：yuansenzhou123，负责自主改进与本次接入 |
| 方法ID | group_a088_easy |
| 本组Fork | https://github.com/yuansenzhou123/algorithm_research_frontend |
| 提交分支 | group_a088_submission |

本组研究在保留语音内容和情绪的同时改变说话人身份。工作包括按EASY论文思路的独立实现，以及基于预训练FACodec的残差过滤、残差预测和特征再生。当前平台运行两种自主改版：来源残差直通与双供体加噪，不将其称为原论文等规模复现。

## 2. 论文与代码来源

- EASY: Emotion-aware Speaker Anonymization via Factorized Distillation，Jixun Yao、Hexin Liu、Eng Siong Chng、Lei Xie，Interspeech 2025。[原论文](https://www.isca-archive.org/interspeech_2025/yao25_interspeech.pdf)
- FACodec为NaturalSpeech 3的语音属性分解编解码器。本组使用预训练编解码骨干，并不使用整套TTS扩散模型。[上游代码](https://github.com/lifeiteng/naturalspeech3_facodec)、[预训练资源](https://huggingface.co/Amphion/naturalspeech3_facodec)。
- 本组算法与原生独立实现：[algorithms/group_a088_easy](algorithms/group_a088_easy/)。该链接在本次提交分支内，提交版本由当前PR的commit固定。
- [第三方来源和许可证](algorithms/group_a088_easy/THIRD_PARTY.md)。保留Amphion、emotion2vec/FunASR及其他原有文件头；不提交上游权重和受限语料。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现及验证 |
| --- | --- | --- |
| 原生EASY独立实现 | 已实现，未达到论文指标 | [代码](algorithms/group_a088_easy/native_easy/easy_repro/)、[复现报告](docs/group_a088/reproduction-report.md) |
| FACodec来源残差直通 | 已实现并提供HTTP推理 | [模型](algorithms/group_a088_easy/model_parts.py)及输入输出样例 |
| 双供体加噪残差预测 | 已实现并提供HTTP推理 | [推理](algorithms/group_a088_easy/inference.py)与[参数记录](public/samples/group_a088_easy/sample-results.json) |
| 音色情绪偏移 | 实验诊断完成，未接入单文件服务 | 需要来源说话人分组，不冒充无标签匿名器 |
| 韵律与残差再生 | 有实验与试听记录，三项同口径结果未补齐 | 详见复现报告 |
| 全量正式EER | 本次提交未重新完成 | S-ECAPA不冒充全量正式成绩 |

平台适配新增独立HTTP服务、外部资产摘要校验、文件解码与参数验证、结果下载、CORS及结果过期处理。真实上传会调用模型，不会返回预制样例。

## 4. 输入、输出与参数

输入 `audio`：必填WAV，8MB以内、0.1–30秒、单/双声道、8–96kHz，服务统一为16kHz单声道。原始输入不保存到硬盘。

| 参数 | 类型 | 默认值和范围 | 含义 |
| --- | --- | --- | --- |
| variant | select | two；可选d2000/two | 来源残差直通或双供体加噪残差预测 |
| seed | integer | 2025；0–2147483647 | 伪说话人采样种子 |

输出为16kHz单声道PCM16 `anonymous.wav` 和 `parameters.json`。参数报告记录实际输入摘要、模型选项、采样键与运行时间，不给用户上传音频虚构WER/UAR/EER。

## 5. 环境与安装

前端要求Node.js 22+，后端以Python 3.12、PyTorch 2.7.1 CPU环境进行本次实际验证。依赖见 [requirements.txt](algorithms/group_a088_easy/requirements.txt)。历史训练使用过单张V100及RTX3090，本次平台接入不需要开云GPU。

权重放在仓库外：公开预训练来源、本组权重的获取条件、文件名及校验方式见 [算法运行说明](algorithms/group_a088_easy/README.md)。本组训练权重尚未提供公共托管地址，需向组员获取独立资产包；只克隆前端而缺少资产不能执行模型。权重不夹带在课程成果仓库。

## 6. 启动与第一次处理

仓库根目录依次执行：

```bash
python -m venv .venv
# 激活后端虚拟环境后：
python -m pip install -r algorithms/group_a088_easy/requirements.txt
python algorithms/group_a088_easy/check_assets.py --assets /absolute/path/to/a088-assets
python algorithms/group_a088_easy/server.py --assets /absolute/path/to/a088-assets --output-dir /absolute/path/to/a088-results --device cpu
```

新开终端，在仓库根目录执行：

```bash
npm install
npm run dev
```

打开终端显示的本机页面，进入“EASY语音匿名化复现与改进”，或访问 `#/methods/group_a088_easy`。选择样例“用样例试一试”，保持 `variant=two, seed=2025` 后开始处理；也可以上传自己的短WAV。结果区可播放匿名音频、下载WAV及处理记录。服务默认 `http://127.0.0.1:8765/process`，不是公网常驻接口。

方法配置：[public/methods/group_a088_easy.json](public/methods/group_a088_easy.json)。若自行部署公网服务，需要更新endpoint、结果public URL及CORS；HTTPS前端必须配HTTPS后端。输出目录为启动命令指定位置，不位于git仓库；保留一小时并由后续请求清理，服务停止后可删除该独立结果目录。

## 7. 样例与实际结果

样例选用公开授权的LibriSpeech语句1272-135031-0011，CC BY 4.0，不发布IEMOCAP展示录音。[来源与授权](public/samples/group_a088_easy/ATTRIBUTION.md)。

| 样例 | 输入 | 实际输出 | 参数 |
| --- | --- | --- | --- |
| 来源残差直通 | [input.wav](public/samples/group_a088_easy/input.wav) | [output-d2000.wav](public/samples/group_a088_easy/output-d2000.wav) | variant=d2000, seed=2025 |
| 双供体加噪 | [input.wav](public/samples/group_a088_easy/input.wav) | [output-two.wav](public/samples/group_a088_easy/output-two.wav) | variant=two, seed=2025 |

观察内容是否清楚、音色是否改变及是否有合成失真。样例不是整个数据集成绩；服务用输入采样SHA256作键，与历史语句ID采样不同。实际输出与耗时证据见 [样例运行记录](public/samples/group_a088_easy/sample-results.json)。

完整开发集历史结果：来源残差直通 WER 2.29%、UAR 63.08%、S-ECAPA EER 12.06%；双供体加噪分别2.58%、56.51%、22.06%。带标签辅助的音色情绪偏移诊断分别2.58%、60.01%、23.06%。S-ECAPA是独立小规模重训，不等于论文正式EER。完整口径、统计区间和局限见报告。

## 8. 验证与限制

本次前端测试、构建及两种真实模型的HTTP上传、下载结果记录见 [接入验证](docs/group_a088/validation.md)。不将纯mock测试写成模型推理验证。

接口仅在组员启动本机服务期间可用，不提供持续在线公网GPU。串行处理，忙时429；30秒音频在CPU上可能较慢，首次残差预测会加载情绪教师。浏览器取消等待不保证取消底层推理。结果有一小时保留期；这些行为详见算法运行说明。

本组没有获得三项同时达到论文水平、且与论文协议完全对齐的系统。音色情绪偏移需要来源说话人分组；部分再生方案出现自然度和测试泛化损失。VPC2022/2024协议差异及T10分数来源是需要澄清的问题，不据此指控原论文结果错误。

## 9. 附加文档入口

- [复现与改进报告](docs/group_a088/reproduction-report.md)
- [算法安装、资产及接口说明](algorithms/group_a088_easy/README.md)
- [本次接入验证记录](docs/group_a088/validation.md)
- [独立重训EER原始结果](algorithms/group_a088_easy/evidence/tsdelta_secapa_comparison.json)
- [来源、许可证及修改说明](algorithms/group_a088_easy/THIRD_PARTY.md)
- [公开样例授权](public/samples/group_a088_easy/ATTRIBUTION.md)
- [原生训练的历史说明](algorithms/group_a088_easy/native_easy/REPRODUCE.md)

成果PR按仓库要求保持打开供反馈，后续更新同一分支，不自行合并或关闭。
