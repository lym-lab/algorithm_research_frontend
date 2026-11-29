# 第18组 · 面向重建失真的 AlignMark 语音水印复现

毛悦琮负责算法复现、评测和网页推理接入，陈庚泉负责汇报材料整理与展示。两位成员通过小组账号 `@maoyuecong682` 提交。方法 ID 为 `alignmark_repro`。[小组提交分支](https://github.com/maoyuecong682/Feature-Aligned-Speech-Watermarking-for-Robustness-to-Reconstruction-Distortions/tree/group_18_submission) · [成果 PR](https://github.com/lym-lab/algorithm_research_frontend/pull/5)

## 方法与样例

AlignMark 将 16 位消息嵌入语音，目标是在降噪、编解码等重建处理后仍能读出消息。论文由 Haiyun Li、Shuhai Peng、Zhisheng Zhang、Jingran Xie、Xiaofeng Xie、Hanyang Peng、Zhiyong Wu 发表于 ICME 2026。本组使用作者发布的模型和 SpeechTokenizer，在 Windows 上适配音频读写，并将上传、嵌入和下载接入网页。[论文](https://arxiv.org/abs/2606.11828) · [作者代码与权重，固定版本](https://huggingface.co/haiyunli/AlignMark/tree/12f44a2d325e83cabc5832e33e3e650247fa7c4c) · [作者的 Apache 2.0 许可证](https://huggingface.co/haiyunli/AlignMark/blob/12f44a2d325e83cabc5832e33e3e650247fa7c4c/LICENSE) · [本组后端](backend/alignmark_service.py)

| 输入或输出 | 网页用法 |
| --- | --- |
| `input_file` | 必填，一条 WAV 或 FLAC，最大 50 MiB、最长 60 秒、最多 8 声道。服务将输入混为单声道。 |
| `payload` | 必填字符串，恰好 16 个 0 或 1，默认值为 `1001011011010110`。 |
| `alignmark.wav` | 含指定水印的 16 kHz 单声道 WAV，可试听或下载。 |

公开样例取自 VCTK 0.92 的 `p225_010_mic1`，输出使用默认水印生成。可交替试听相同位置的辅音和停顿。[原始录音](public/samples/alignmark_repro/original.flac) · [水印录音](public/samples/alignmark_repro/marked.wav) · [网页方法配置](public/methods/alignmark_repro.json)

VCTK 语料由 Christophe Veaux、Junichi Yamagishi 和 Kirsten MacDonald 制作，按 CC BY 4.0 发布。输出样例包含采样率转换和水印嵌入。[语料来源](https://datashare.ed.ac.uk/handle/10283/3443) · [语料许可证](public/samples/alignmark_repro/LICENSE.txt)

## 安装与首次运行

网页试听只需 Node.js。处理新录音还需要 Python 和模型。验证环境为 Windows、Node.js 24.18、Python 3.12.7、PyTorch 与 torchaudio 2.10 CPU 版、Intel Core i5-13500H、约 16 GB 系统内存。CPU 推理无需 CUDA，最低内存未测定。[Python 依赖](backend/requirements.txt) · [前端依赖](package.json)

在提交分支根目录打开 PowerShell，创建环境并安装依赖：

```powershell
py -3.12 -m venv "$env:LOCALAPPDATA/alignmark-inference"
$python = "$env:LOCALAPPDATA/alignmark-inference/Scripts/python.exe"
& $python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r backend/requirements.txt
```

已有本地镜像时，后端会读取相邻的 `AlignMark_本地镜像/upstream/AlignMark`。新机器可用以下命令下载相同版本到仓库外，然后在同一终端启动后端：

```powershell
$env:ALIGNMARK_MODEL_DIR = Join-Path $env:LOCALAPPDATA 'AlignMark-model'
& $python -c "import os; from huggingface_hub import snapshot_download; snapshot_download('haiyunli/AlignMark',revision='12f44a2d325e83cabc5832e33e3e650247fa7c4c',local_dir=os.environ['ALIGNMARK_MODEL_DIR'],allow_patterns=['*.py','*.json','*.pt','*.pth','LICENSE'])"
& $python backend/alignmark_service.py
```

服务载入权重后监听 `127.0.0.1:8765`。保留终端，在第二个终端启动网页：

```powershell
npm ci
npm run dev -- --port 5173 --strictPort
```

1. 打开 [本机方法页](http://127.0.0.1:5173/#/methods/alignmark_repro)，点击「用样例试一试」，保留默认水印。
2. 点击「开始处理」。网页向 `POST /alignmark/embed` 发送录音和参数，页面显示实际等待时间。一次处理一条，耗时随录音长度和 CPU 而变。
3. 在结果区试听并下载 WAV。换一条自己的录音和一组水印即可再做一次。服务和页面均使用本机回环地址，处理新音频期间后端须保持运行。
4. 「清空本页」释放当前页面中的素材。取消等待会中止浏览器请求，已开始的本机计算仍可能完成。服务正常退出时清理临时结果，已下载文件由使用者管理。

## 复现实验与验证

本组实现了失真处理、六种方法的统一评测、三种消融和真人 ABX 听测。VCTK、LibriSpeech 和 LJSpeech 各取 200 条。表 IV 的作者权重行得到 ACC 0.96、FAR 0.13、PESQ 3.15、STOI 0.95。三种消融各训练 12 轮。同预算完整模型重训尚未完成。盲听由 5 位听者完成 300 次作答。[复现代码](repro/) · [实验配置](repro/protocol.json) · [表 I–IV](results/Tables_I-IV.html) · [表 IV 数据](results/Table_IV.csv) · [盲听图](results/Fig3_ABX_5_listeners.png) · [盲听统计](results/ABX_5_listeners.csv)

端到端验证另选 `p226_003_mic1.flac`，通过网页嵌入 `0101101100110101` 并下载 8.01 秒的 WAV。对下载件解码，16 位全部匹配。项目测试命令为 `npm test` 和 `npm run build`。论文未公开全部测试清单和重建设置，复现采用的抽样种子、失真参数及指标定义详见实验配置。

## 附加文档

- [复现代码与离线实验说明](repro/README.md) · [11 月 25 日阶段报告](repro/reproduction_report_zh.md)。阶段报告记录当时的进展，上方表 IV 与盲听统计包含后续实验结果。
- [平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查清单](docs/接入自查清单.md)
- [提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [贡献约定](CONTRIBUTING.md)
