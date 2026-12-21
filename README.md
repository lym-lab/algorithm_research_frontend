# A039 KeyBound 语音水印复现与工程验证

## 1 小组与项目

组号为 A039，选题为 KeyBound 语音水印复现与工程验证。宋博远任组长，张祎桥负责 GitHub 提交。[小组提交分支](https://github.com/zhan-oss/algorithm_research_frontend/tree/a039_submission)的方法 ID 为 `a039_keybound`。

|成员与 GitHub 用户名|分工|
|---|---|
|张祎桥（[zhan-oss](https://github.com/zhan-oss)）|负责前端与接口开发、华为云部署调试、窗口聚合及局部水印加分研究、实验报告撰写与提交材料整理。
|宋博远（[Ganymede213](https://github.com/Ganymede213)）|负责论文核心算法复现、模型训练、两组消融实验和三组外部基线测试。|

本组给单声道语音嵌入 16 位消息，分开判断是否存在水印和是否符合登记来源。用户可以下载水印 WAV 再上传，比较不同密钥下的验证结果。

## 2 论文与代码来源

依据 Zhu 等人（2026）的 [KeyBound: Keyed and Host-Bound Learned Audio Watermarking for Speech Provenance](https://arxiv.org/abs/2609.26235) 独立实现。[推理模型](algorithms/a039_keybound/deployment/model/)和[服务代码](algorithms/a039_keybound/)随本分支提供。[组内项目快照](https://github.com/Ganymede213/a039-keybound-smoke/tree/0e6ad5d0bd58f905d0fd0e1735c149b1c279e472)含训练评测资料，访问可能需要授权。本地推理无需克隆该仓库。

前端基于[课程平台](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)。语音取自 [LibriSpeech](https://www.openslr.org/12/) test-clean 1089-134686，Panayotov 等，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 截取、嵌入水印。离线对照使用 [AudioSeal 0.2.1](https://github.com/facebookresearch/audioseal)、[WavMark](https://github.com/wavmark/wavmark/tree/6ab3bf7ce0679e5b5cfeff3a62e8df9cd2024b37)、[Timbre](https://github.com/TimbreWatermarking/TimbreWatermarking/tree/c41e7d75637f162d462ef2159acc5149b6c8071a) 的发布权重。上述代码与权重遵循各项目许可，不随本方法分发。

## 3 实现范围

实现 XOR 掩码、宿主特征调制及双头检测，使用 128×100 潜在表示。完整模型和两组消融各训练 30,000 步。新增[平台适配器](algorithms/a039_keybound/platform_api.py)，由[方法配置](public/methods/a039_keybound.json)与[索引](public/methods/index.json)注册。统一前端可嵌入、验证和下载结果，逐窗时间轴位于[独立网页](algorithms/a039_keybound/local_app/)，两种入口分别运行。

## 4 输入与输出

|字段|格式和默认值|约束与用途|
|---|---|---|
|input_file|单个 WAV，必填|16 kHz、单声道、PCM16，1–120 秒，最多 4 MB|
|mode|枚举，默认 embed|embed 嵌入并验证，verify 仅验证|
|message|文本 1011001010010110|16 位二进制登记消息|
|secret|文本 0011100101011010|16 位演示密钥，平台参数记录含该字段，仅用演示值|

POST /process 接收 multipart 文件、method_id 和 parameters JSON 字符串。embed 返回 marked.wav 和 verification.json，verify 只返回 JSON，含存在性分数、逐窗匹配、通过数和来源结论。

## 5 环境与权重

Windows x64、Python 3.12.10、PyTorch 与 torchaudio 2.7.1 CPU、Node.js 24.22.3，单进程两线程，无需 CUDA。[依赖表](algorithms/a039_keybound/requirements.txt)。在仓库根目录用 PowerShell 执行：

~~~powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchaudio==2.7.1
.venv/Scripts/python.exe -m pip install -r algorithms/a039_keybound/requirements.txt
~~~

[百度网盘下载 A039-KeyBound 模型权重](https://pan.baidu.com/s/1FXdBb0McpJMDgzyo8R72Dg?pwd=1234)，提取码 `1234`。下载文件夹内的完整模型 `keybound.pt`（3,446,147 字节）。下载后放到 `algorithms/a039_keybound/deployment/model/keybound.pt`，也可将环境变量 KEYBOUND_MODEL_DIR 指向模型脚本和权重所在目录。启动时核对 SHA-256 `3202b06bd8306dc3d9edeb3c904ad78f724f9421a036cd0784878a3bf0d94d96`。

## 6 启动方法

终端一先运行[接口回归](algorithms/a039_keybound/course_http_smoke.py)，看到 PASS 后启动服务并保持运行。

~~~powershell
.venv/Scripts/python.exe algorithms/a039_keybound/course_http_smoke.py
.venv/Scripts/python.exe algorithms/a039_keybound/platform_api.py
~~~

终端二执行：

~~~powershell
npm install
npm test
npm run build
npm run dev -- --strictPort
~~~

打开[本机方法页面](http://127.0.0.1:5173/#/methods/a039_keybound)，或搜索 KeyBound。默认连接 http://127.0.0.1:18765/process ，两进程须与浏览器同机。只允许本机 5173 端口来源。换地址需同步调整配置和 KEYBOUND_ALLOWED_ORIGINS。可另用 `.venv/Scripts/python.exe algorithms/a039_keybound/local_app/server.py` 启动独立网页，访问 http://127.0.0.1:8765/ 。

## 7 复现样例

选择[原音](public/samples/a039_keybound/input.wav)和默认参数，点“开始处理”。试听并下载[参考水印音](public/samples/a039_keybound/marked.wav)对应的实际输出，再选 verify 上传下载的文件。默认密钥匹配 16/16，换 1101001101010001 匹配 8/16，来源未通过。结果区可分别下载音频与报告。网页清空移除页面引用，服务将结果保存在内存，链接 10 分钟有效，最多缓存 32 项，重启清空。取消等待不保证停止服务端推理。

## 8 验证与限制

2026-12-19 本地验证，平台测试 6/6、生产构建、方法配置校验、接口回归均通过。固定样例重新嵌入与参考 WAV 字节一致。Chrome 另传 10 秒语音，实际下载 WAV 和 JSON，回传正确密钥通过 19/19 窗，演示错钥 0/19。单次本机嵌入并验证约 1.1 秒，耗时随设备和时长变化。服务按需本地启动。华为云已验收独立网页，统一平台的 /process 在本地验证。

单窗存在性阈值约 0.196266，消息至少匹配 14/16 位，任一窗满足两项即确认来源。近邻密钥可能通过，不能用于强身份认证。40 条十秒原音中，至少两窗规则将存在性误报从 9 条降至 3 条。另一次来源投票实验中，全部有效窗通过使平均误通过错钥数下降 30.81%。两项都是候选规则，未替换默认判定。

## 9 证据与附加材料

- [平台实测](algorithms/a039_keybound/platform.png)、[时间轴截图](algorithms/a039_keybound/coverage/timeline.png)
- [窗口投票汇总](algorithms/a039_keybound/window_study/results/summary.csv)、[逐条数据](algorithms/a039_keybound/window_study/results/trials.csv)、[抽样索引](algorithms/a039_keybound/window_study/results/sources.csv)
- [局部水印汇总](algorithms/a039_keybound/coverage/results/summary.csv)、[逐条数据](algorithms/a039_keybound/coverage/results/trials.csv)、[逐窗数据](algorithms/a039_keybound/coverage/results/windows.csv)、[抽样索引](algorithms/a039_keybound/coverage/results/sources.csv)
- [课程接入规范](docs/算法接入规范.md)、[提交指南](docs/算法提交指南.md)、[平台使用说明](docs/使用说明.md)、[小组模板](docs/小组README模板.md)、[自查清单](docs/接入自查清单.md)
