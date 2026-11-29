# 第 18 组 · AlignMark 语音水印复现

毛悦琮、陈庚泉。我们复现了 AlignMark 的 16 位语音水印嵌入、提取、鲁棒性与感知质量评测。网页可试听同一条 VCTK 录音嵌入水印前后的效果。

## 运行展示

安装 Node.js 及项目依赖后运行 `npm ci` 和 `npm run dev`，打开终端显示的地址并选择「AlignMark 语音水印复现」。方法 ID 为 `alignmark_repro`。输入为一段音频和一个 16 位二进制水印，输出为带水印的 WAV。网页通过本机 CPU 推理服务嵌入水印。

## 实验结果

[表 I–IV 汇总](results/Tables_I-IV.html) · [表 IV](results/Table_IV.csv) · [五人盲听图](results/Fig3_ABX_5_listeners.png) · [复现脚本](repro/)

客观评测使用 VCTK、LibriSpeech、LJSpeech 各 200 条。真人 ABX 由 5 位听者完成 300 道题。三种消融变体使用 12 轮训练预算，表 IV 的完整模型行使用作者发布权重。同预算完整模型重训未完成。

## 来源和依赖

[论文](https://arxiv.org/abs/2606.11828) · [作者代码与权重](https://huggingface.co/haiyunli/AlignMark/tree/12f44a2d325e83cabc5832e33e3e650247fa7c4c) · [实验配置](repro/protocol.json) · [前端方法配置](public/methods/alignmark_repro.json)

浏览网页样例无需下载模型。重新运行训练与评测需要单独准备语料、上游模型和训练环境。

### 本机推理

后端在启动时加载作者的 AlignMark 和 SpeechTokenizer 权重。本工作区默认使用相邻的 `AlignMark_本地镜像/upstream/AlignMark`。如果模型放在其他位置，将 `ALIGNMARK_MODEL_DIR` 设为含 `main.py`、`weight.pth` 和 `speechtokenizer/` 的目录。

在仓库根目录用 PowerShell 启动本机已配置的推理环境，保持进程运行：

```powershell
& "$env:LOCALAPPDATA/alignmark-inference/Scripts/python.exe" backend/alignmark_service.py
```

在另一终端运行 `npm run dev`，打开 `http://127.0.0.1:5173/#/methods/alignmark_repro`。选择 60 秒以内的 WAV 或 FLAC，输入 16 位二进制水印后点击「开始处理」，即可试听或下载本机生成的 16 kHz 单声道 WAV。
