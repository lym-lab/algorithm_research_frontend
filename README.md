# 第75组 · 面向个性化语音生成的主动语音隐私保护

非开源选题 A033 · 方法 ID 为 `asvp_a033` · 提交账号 [@anything0000](https://github.com/anything0000)

陈玫霖和汪白芸各承担约一半工作。两人按周轮流负责当周任务，每周末共同讨论实验结果和下一步计划，完成交接。

## 方法与成果

我们复现了 Chen 等人的 [Adversarial Speech for Voice Privacy Protection from Personalized Speech Generation（ICASSP 2024）](https://arxiv.org/abs/2401.11857)。使用 [Coqui TTS](https://github.com/coqui-ai/TTS) 的 YourTTS 预训练说话人编码器，在频谱幅度上迭代更新扰动，保留原相位重建语音。平台提供普通 I-FGSM 保护，不包含克隆生成或身份打分。

10 位留出说话人的平均克隆身份相似度从 0.4281 降至 0.1318，参考语音 STOI 为 0.9974。测试包含数字传播和设备重录。我们还尝试了 EOT 和听觉掩蔽。后者在 8 人开发实验中改善了重采样表现，白噪声下仍未稳定改善。结果仅针对当前模型和样本，不能保证阻止声音克隆。

## 输入与输出

[配置](public/methods/asvp_a033.json) · [目录索引](public/methods/index.json) · [接口实现](algorithms/asvp_a033/service.py)

上传一个 reference 字段的 WAV 文件，最多 20 MiB，3–60 秒，单声道或双声道，8–192 kHz。取前 6 秒以内的录音，转为 16 kHz 单声道。iterations 为 1–50 的整数，默认 25，控制梯度更新次数。固定频谱预算 0.02、步长 0.0004。输出为 protected.wav。

[原始输入](public/samples/asvp_a033/input.wav) · [25 步实际输出](public/samples/asvp_a033/output.wav)。样例来自 [LibriSpeech](https://www.openslr.org/12/) 的 2830-3979-0000，原语料由 Panayotov 等整理，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，经过裁剪和归一化，输出另加频谱扰动。Coqui TTS 0.22.0 代码遵循 MPL 2.0，模型权重另按上游规定获取。

## 本地运行

后端使用 Windows、Python 3.10、CPU。从[提交分支](https://github.com/anything0000/algorithm_research_frontend/tree/codex/group75)根目录运行以下 PowerShell 命令。依赖见[版本清单](algorithms/asvp_a033/requirements.txt)，首次下载 [YourTTS 权重](algorithms/asvp_a033/scripts/prepare_model.py)需要网络。

~~~powershell
cd algorithms/asvp_a033
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_model.py
.\.venv\Scripts\python.exe -m uvicorn service:app --host 127.0.0.1 --port 8010
~~~

另开终端，在平台根目录使用 Node.js 22 LTS，运行 npm install 和 npm run dev。访问 http://localhost:5173/#/methods/asvp_a033 ，加载样例，保留 25 步，点击开始处理，试听并下载输出。

接口 POST http://127.0.0.1:8010/process 仅供本机使用。取消等待不会终止计算。结果只在内存中保留最近 20 条，最长 10 分钟，重启即清除。已通过本地应用内请求验证实际 WAV 输入、运算和结果读取。
