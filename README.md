# 第N045组-Blind and Robust Watermarking Framework for Audio Signals

第 N045 组 · 宋泽凯（[chuoo](https://github.com/chuoo)）独立完成论文分析、算法实现、实验、平台适配与验证。

[提交分支 group_n045_submission](https://github.com/chuoo/algorithm_research_frontend/tree/group_n045_submission) · [方法配置](public/methods/lwt_v3_audio.json) · [接口实现](algorithms/lwt_v3_audio/server.py) · [算法源码](algorithms/lwt_v3_audio/audio_watermark) · [样例](public/samples/lwt_v3_audio)

## 方法与来源

给一段 WAV 写入短句，再只用下载的音频和固定的公开配置读回。平台方法 ID 为 `lwt_v3_audio`。演示时可以把文字输入框改成其他内容，验证提取过程不依赖原短句。

- S. Mushtaq、S. Mehraj、S. A. Parah，[Blind and Robust Watermarking Framework for Audio Signals](https://doi.org/10.1109/ICRITO61523.2024.10522195)，ICRITO 2024。
- 未取得作者代码、原始音轨和完整判决参数。自行实现二维 Haar、LH 子带分块及阈值写入。V1 按印刷公式，V2 在符号判决假设下修改零分支。论文属于部分复现。
- V3 是独立扩展。用 1024 点分帧、Haar 低频投影和 DCT 系数对表达比特，结合自适应间隔、纠错、交织与多副本投票，保持音频原长。平台接入 V3 无密钥短句模式。V1、V2、图案和攻击实验见[完整项目 a1b6a1c](https://github.com/chuoo/lwt-audio-watermark/tree/a1b6a1c73dc9da13007f18a6f7ed3779d4a72479)及[对照数据](https://github.com/chuoo/lwt-audio-watermark/tree/a1b6a1c73dc9da13007f18a6f7ed3779d4a72479/results/v3)。
- 基于 [lym-lab 课程前端](https://github.com/lym-lab/algorithm_research_frontend) 新增方法、索引、样例与本机 multipart 接口。依赖使用原项目许可，包括 [NumPy](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) 与 [SciPy](https://github.com/scipy/scipy/blob/v1.16.3/LICENSE.txt)。

## 本机启动

验证环境为 Windows、Python 3.13.9、NumPy 2.3.5、SciPy 1.16.3、Node.js 24.20.0 和 Intel Core i9-13980HX。CPU 串行处理，无需 GPU、CUDA 或模型权重。未测最低内存需求。[Python 依赖](algorithms/lwt_v3_audio/requirements.txt) · [前端依赖](package.json)

在 PowerShell 中运行以下命令。虚拟环境放在仓库外。

```powershell
git clone -b group_n045_submission https://github.com/chuoo/algorithm_research_frontend.git
cd algorithm_research_frontend
python -m venv ../n045-env
../n045-env/Scripts/python.exe -m pip install -r algorithms/lwt_v3_audio/requirements.txt
../n045-env/Scripts/python.exe algorithms/lwt_v3_audio/server.py
```

保持终端开启。在仓库根目录另开一个终端运行以下命令。

```powershell
npm install
npm run dev -- --port 5173 --strictPort
```

打开[方法页面](http://127.0.0.1:5173/#/methods/lwt_v3_audio)，或搜索“音频盲水印”。点击“用样例试一试”，保留默认值，点击“开始处理”。试听并下载水印 WAV。刷新后上传下载文件，操作选“独立提取”，点“开始处理”。应显示“校验通过 · V3 答辩 1221”。

## 输入、参数和结果

| 字段 | 类型与默认值 | 约束或用途 |
| --- | --- | --- |
| audio | 必填，单个 WAV | 44.1 kHz、单声道、PCM16，至少 21504 点，最大 4 MiB（约 47.55 秒） |
| action | 枚举，embed | embed 写入，extract 独立读取 |
| message | 文本，V3 答辩 1221 | 嵌入时必填，UTF-8 最多 22 字节，提取时忽略 |
| sync | 布尔，true | 仅提取时有效，开启后尝试 0 至 32 点偏移，关闭时只读原起点 |

接口为 `POST http://127.0.0.1:8765/process`，按[平台规范](docs/算法接入规范.md)发送 audio 文件、method_id 和 JSON 字符串 parameters。仅本机运行，允许 localhost 和 127.0.0.1 的 HTTP 5173、4173 端口。原项目的云端页面使用另一套协议，本次适配无需服务器账号。

嵌入返回 watermark.wav 和 report.json，报告含恢复文字、采样点数、重复数、SNR 及量化后 BER。提取只返回校验报告和读出的文字、偏移，无原始负载时不计算 BER。失败时显示原因。结果在内存中最多保存 10 分钟、最多 32 个文件，先到上限时淘汰最早的文件。取消浏览器等待后已开始的处理可能继续。两个终端分别按 Ctrl+C 停止，算法服务退出即清空缓存。

## 样例、验证与限制

[输入 WAV](public/samples/lwt_v3_audio/input.wav) → [输出 WAV](public/samples/lwt_v3_audio/output.wav)。默认短句，15 份副本，654444 个采样点，前后均为 14.84 秒。实测 SNR 26.021 dB，BER 0%。本机一次处理约 0.2 秒。Edge 已验证样例加载、下载、刷新、重传和独立提取，下载文件与提交样例逐字节相同。

录音为 Garth Comira 朗读的 *Ashiel Mystery - A Detective Story* 第 2 章，来自 [LibriSpeech SLR12](https://www.openslr.org/12/) 的 [5703-47212-0000.ogg](https://librosa.org/data/audio/5703-47212-0000.ogg)。转单声道、重采样至 44.1 kHz、增益 0.5、量化为 PCM16，输出另嵌入短句。两份录音均按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。

另用 24 条合成信号和 6 段录音，固定短句“答辩 1218”对照。V3 在 MP3 128 kb/s 后完整恢复 30/30，加速 5% 后 0/30。部分样本参与过试调。强嵌入可能产生可闻噪声，峰值过高请先降低增益。CRC 校验不能证明版权归属。

以下命令可复测。前端 6 项测试、生产构建和 [Python 适配测试](algorithms/lwt_v3_audio/test_adapter.py) 2 项已通过。

```powershell
npm test
npm run build
../n045-env/Scripts/python.exe algorithms/lwt_v3_audio/test_adapter.py
```

[使用说明](docs/使用说明.md) · [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [接入自查清单](docs/接入自查清单.md) · [贡献指南](CONTRIBUTING.md)
