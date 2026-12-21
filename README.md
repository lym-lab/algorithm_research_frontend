# 第 N014 组 · 基于 Privacy Transformer 的语音隐私表征学习

李响（[@muzikoxiang](https://github.com/muzikoxiang)）独立完成选题复现、训练、评价及平台适配。方法 ID 为 `group_n014_privacy_transformer`，提交分支为 `group-n014`，计划 Fork 到 [muzikoxiang](https://github.com/muzikoxiang) 名下的 algorithm_research_frontend。

## 1 研究与实现

复现 [Tran 与 Soleymani，INTERSPEECH 2023](https://arxiv.org/abs/2310.17194) 第 3 节的跨人配对回归。独立实现两层四头转换器，冻结 [TorchAudio HuBERT Base](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.HUBERT_BASE.html)（MIT），以标准化原特征为基线。用同一数字的跨人录音训练，按验证损失选择权重。缩小模型并改用 FSDD，只研究数字与已知身份分类，不复现原文全部任务。

[训练与分类器](algorithms/group_n014_privacy_transformer/train.py) · [特征提取](algorithms/group_n014_privacy_transformer/prepare.py) · [接口代码](algorithms/group_n014_privacy_transformer/app.py) · [方法配置](public/methods/group_n014_privacy_transformer.json) · [依赖](algorithms/group_n014_privacy_transformer/requirements.txt)

## 2 运行方式

从项目根目录打开 PowerShell。准备 Python 3.11、Node.js 22+。首次运行需要联网获取数据和模型。已具备项目训练目录时，可将其中的 hubert_fairseq_base_ls960.pth 和 five_seeds/seed_42 原样复制到下列算法目录，跳过 prepare.py 和 train.py。仅使用可信权重。

```powershell
cd algorithms/group_n014_privacy_transformer
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py --seed 42 --out five_seeds/seed_42
.\.venv\Scripts\python.exe check_api.py
.\.venv\Scripts\python.exe app.py
```

第二个终端在仓库根目录执行以下命令。

```powershell
npm install
npm test
npm run build
npm run dev -- --port 5173 --strictPort
```

打开 http://127.0.0.1:5173 ，选择“语音隐私表征学习与身份泄露分析”，上传下方样例，保留默认选项并运行，下载 JSON。接口仅在本机服务运行期间可用。若要复跑五种子实验，使用全新算法目录，完成特征提取后将单次训练命令替换为 `.\.venv\Scripts\python.exe five_seeds.py`，该脚本需要 CUDA 版 PyTorch。

## 3 输入、参数与真实输出

- input_file 必填，单个英文数字 WAV，单声道 PCM16，8 kHz，0.1 至 5 秒，平台限制 1 MB。
- mode 必填。raw 保留基线，private 逐层抽取目标，single 全层共享一个目标（默认），no_id 使用固定编号消融模型。
- seed 必填，0 至 65535 的整数，默认 42，仅控制 private 和 single 的推理抽样。
- POST http://127.0.0.1:8014/process 接收平台 multipart 请求。返回 JSON 下载链接，含数字和六人身份分类的索引与概率。服务不保存录音，内存保留最近 32 份结果，重启清空。CPU 串行处理，浏览器取消等待不会终止已启动的计算。

[输入 WAV](public/samples/group_n014_privacy_transformer/input.wav) · [真实输出 JSON](public/samples/group_n014_privacy_transformer/report.json) · [概率图](public/samples/group_n014_privacy_transformer/output.png)

原实验权重下 single、seed 42 将数字 7 保留为 7，身份预测从真实类别 1 变为 4。样例来自 Jackson 等人的 [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)，7_jackson_0.wav 仅更名，样例与衍生报告按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分享。单条推理与批量评价的抽样和填充不同，重新训练及硬件差异也会影响结果。

## 4 验证与限制

Windows RTX 4060 Laptop GPU、Python 3.11.9、PyTorch 2.10.0+cu126 完成五次训练。特征由 macOS CPU 提取。数字识别均值为 99.40% 至 99.60%，原身份识别从 Raw 的 99.93% 降至 Single 的 60.33%。这是六人闭集测试，不能推断陌生人的真实身份或保证匿名。服务只给分类报告，不输出音频。

macOS CPU 上用 Flask 测试客户端核验四种模式、错误参数、跨域响应和结果读取。前端通过 npm test 及 npm run build。尚未部署公网服务或验证 Windows 浏览器端到端流程，未测峰值内存和单次请求时延。模型及运行环境不随仓库提交。

[实验明细](algorithms/group_n014_privacy_transformer/all_runs.csv) · [统计结果](algorithms/group_n014_privacy_transformer/summary.csv) · [误差棒图](algorithms/group_n014_privacy_transformer/stability.png) · [平台接入规范](docs/算法接入规范.md)
