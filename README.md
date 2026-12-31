# 第A111组　基于 OHNN 的说话人匿名化

聂之翔（[@nzx34982](https://github.com/nzx34982)）独立完成算法复现、训练、音频实验和平台接入。方法 ID 为 `ohnn_voice`。[本组 Fork](https://github.com/nzx34982/algorithm_research_frontend) 的提交分支为 [ohnn-submission](https://github.com/nzx34982/algorithm_research_frontend/tree/ohnn-submission)。

同一段英语短句，分别使用原始和变换后的说话人向量进行重建，观察音色变化和内容保留。可先下载[原声](public/samples/ohnn_voice/input.wav)与[匿名化语音](public/samples/ohnn_voice/output.wav)试听，无需启动服务。

## 方法来源与本组工作

根据 Miao、Wang、Cooper、Yamagishi 和 Tomashenko 的 [Speaker Anonymization Using Orthogonal Householder Neural Network](https://arxiv.org/abs/2305.18823)（2023）实现可学习 Householder 反射。未取得 SSL-SAS 的完整配套权重，音频转换改用 [OpenVoice V2 固定源码](https://github.com/myshell-ai/OpenVoice/tree/74a1d147b17a8c3092dd5430504bd83ef6c7eb23)（MyShell，[MIT 许可](https://github.com/myshell-ai/OpenVoice/blob/74a1d147b17a8c3092dd5430504bd83ef6c7eb23/LICENSE)）。没有训练合成器。

- [LOH 和损失函数](algorithms/ohnn_voice/loh.py)实现 12 层、每层 50 次反射及双向配对 w-AAM。[单元测试](algorithms/ohnn_voice/test_loh.py)对照显式矩阵并检查梯度。
- [训练脚本](algorithms/ohnn_voice/train.py)只更新 LOH 和分类头。早期向量实验采用 192 维 ECAPA。音频实验按[原始划分](algorithms/ohnn_voice/manifest.json)重新提取 256 维 OpenVoice 特征并训练，避免混用不同编码器。
- [本地服务](algorithms/ohnn_voice/service.py)校验模型与预处理来源，处理上传录音并返回两个下载地址。[平台配置](public/methods/ohnn_voice.json)已加入[目录索引](public/methods/index.json)。

## 运行环境与模型准备

实测 Windows 11、i7-14650HX、32 GB 内存，Python 3.14、PyTorch 2.12 CPU、Node.js 24.11.1。无需 CUDA。以下 PowerShell 命令从本分支根目录执行。仓库不含权重，第一次需要准备转换器和训练本组模型。第三方文件放在忽略的目录中。

```powershell
npm.cmd install --no-package-lock
cd algorithms/ohnn_voice
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
git clone https://github.com/myshell-ai/OpenVoice.git third_party/OpenVoice-main
git -C third_party/OpenVoice-main checkout 74a1d147b17a8c3092dd5430504bd83ef6c7eb23
New-Item -ItemType Directory -Force weights/openvoice
```

[依赖清单](algorithms/ohnn_voice/requirements.txt)。从 [ModelScope OpenVoiceV2](https://modelscope.cn/models/myshell-ai/OpenVoiceV2/files) 下载 converter 下的 config.json 和 checkpoint.pth，直接放到 weights/openvoice/。本次使用的文件版本为 f63dce148ca3568d01d391f6f9616a8cd32c0552，服务会检查两个文件的 SHA-256。

从 [OpenSLR 12](https://www.openslr.org/12/) 获取 LibriSpeech dev-clean 并解压到 data/LibriSpeech/dev-clean/，保留录音文件名。样例来自 Panayotov 等人的 LibriSpeech，编号 8297-275155-0007，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。输入由 FLAC 转为 WAV，输出经 OHNN 和 OpenVoice 转换。

```powershell
& $py service.py --cache data/LibriSpeech/dev-clean
& $py train.py --cache openvoice.npz --output runs/penalty/w80 --epochs 80 --cosine-weight 80 --device cpu
& $py service.py
```

如已有对应版本的 third_party、weights 和 runs 目录，可直接运行 `python service.py --base 项目根目录`。服务只监听本机，未提供公网推理。另开终端在前端根目录运行 `npm.cmd run dev -- --strictPort`，进入 [本地方法页](http://127.0.0.1:5173/#/methods/ohnn_voice)，点击“用样例试一试”，再点“开始处理”。可在结果区播放和下载两个文件。

## 输入输出与限制

向 `http://127.0.0.1:8111/process` 发送 multipart POST，包含 method_id=ohnn_voice、parameters={} 和必填文件 audio。仅支持 WAV，1 至 20 秒、最多 5 MB、单双声道、8 至 48 kHz。无需额外参数。固定随机种子 50，转换器 tau 为 0.3。结果为 22.05 kHz 单声道 PCM16 的 reconstruction.wav（普通重建）和 anonymous.wav（匿名化）。仅使用有权处理的录音。

服务串行处理。取消前端等待不会中断已开始的计算。最近 20 个输出文件留在内存，结束服务后清空。仅允许本机 5173 和 4173 端口的前端跨域访问。

## 验证结果与附加资料

平台 `npm test` 通过 6 项，`npm run build` 成功。使用已有权重实测 8297 和 6295 两条录音，HTTP 处理约 3.4 至 4.1 秒，四份返回音频与离线结果逐采样最大相差一个 PCM16 量化单位。缺少输入返回 400。未在全新环境从头训练验证。

[实验报告 PDF](algorithms/ohnn_voice/A111-Report.pdf)和[六句音频评估表](algorithms/ohnn_voice/summary.csv)记录了实验条件。独立 ECAPA 测得，原声与普通重建的平均余弦相似度为 0.7969，与匿名化语音为 0.5226。对应 STOI 从 0.9337 降到 0.7819。五个人的六句话同时用于选模型和展示，部分说话人仍可辨认，不能据此保证隐私安全。
