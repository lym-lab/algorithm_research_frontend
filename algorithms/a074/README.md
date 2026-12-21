# A074 · 深度学习音频水印与剪辑鲁棒性实验

本项目在音乐中嵌入 100 位二进制消息，模拟音频剪辑，再从处理后的声音中读回消息。网页对比三种方法的提取结果，支持试听、下载和重新上传验证。

课程选题来自 Wen 等人的 [Robust Audio Watermarking Against Manipulation Attacks Based on Deep Learning](https://doi.org/10.1109/LSP.2024.3501285)（IEEE Signal Processing Letters，2025）。小组根据论文独立实现并训练模型，对未公开的网络细节和处理参数做了近似。下文的“原始复现”均指本项目实现，论文参考值另列。

**首次演示只需 CPU、正式权重和随项目提供的示例音乐。** 无需训练、下载完整数据集或登录华为云。只想看实验数据，可直接查看[百首测试结果](#百首测试结果)。

课程统一前端请按[项目首页](../../README.md)操作。本页为独立实验台和批量评测说明。

## 快速启动

从 GitHub 下载 ZIP 并完整解压，或克隆仓库。以下命令中的项目目录均指仓库内的 `algorithms/a074/`。进入同时包含 `demo.py`、`requirements.txt` 和 `start.cmd` 的目录，以下命令均在该目录执行。网页需要 Python 后端运行，直接打开 HTML 文件无法调用模型。

### 1. 准备模型权重

**[百度网盘下载 A074_weights.zip](https://pan.baidu.com/s/1j6SzVCn9NmstU7AGR9qmaA)　提取码 `cmpn`**　约 2.9 MB

如果已有下表第一行的文件，可以直接进行网页演示。仓库的 `.gitignore` 默认忽略 `*.pt`，从 GitHub 下载后请先检查。

| 解压后相对于 `algorithms/a074/` 的路径 | 用途 |
|---|---|
| `runs/night_2000/best.pt` | 正式训练第 20,000 步权重，网页和批量评测使用 |
| `runs/pilot_20261215_002745/best.pt` | 先导训练权重，正式重训的默认起点 |

把压缩包内的 `runs` 文件夹合并到 `algorithms/a074/` 目录的 `runs`，保留原有实验记录。两个权重同名，请保持目录层级。若浏览器将文件保存在 Windows 默认下载目录，可在 PowerShell 执行以下命令。已有自定义权重时先备份。

~~~powershell
$zip = "$HOME\Downloads\A074_weights.zip"
Get-FileHash $zip -Algorithm SHA256
Expand-Archive -LiteralPath $zip -DestinationPath .
Test-Path .\runs\night_2000\best.pt
~~~

最后一条命令应返回 `True`。若得到 `A074_weights/runs/...` 或 `runs/runs/...`，请将内层 `runs` 移到与 `demo.py` 同级的位置。

<details>
<summary>核对 SHA-256（本组原始文件）</summary>

~~~text
8834f979a8636a899b81257f18160aae35067011dc1a502ed7b1273152c18c58  A074_weights.zip
b8558398859b8f844a24afef3c5b887667df08000c2678373f10d5c9728c75ca  runs/night_2000/best.pt
547b98ec005a65c5e7cf6b6c51fb927dfad7134bd0a0dcd83db66c22f0059f3b  runs/pilot_20261215_002745/best.pt
~~~

比较时忽略字母大小写。若校验不一致，先核实下载来源和版本再加载。

</details>

### 2. 安装依赖并启动

推荐 64 位 Python 3.11。依赖见 [requirements.txt](requirements.txt)。Windows 实验环境为 Python 3.11.9、PyTorch 2.8.0+cu126 和 RTX 4060 Laptop 8 GB。下列命令使用虚拟环境，首次安装需要联网。

**Windows PowerShell**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
~~~

以后直接双击 `start.cmd`。启动程序会优先使用项目中的虚拟环境，并自动选择可用的 CUDA 或 CPU。若没有 `python` 命令但安装了 Python 启动器，第一行可改为 `py -3.11 -m venv .venv`。

**Linux（Ubuntu，CPU 演示）**

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py runs/night_2000/best.pt --device cpu --port 8076
~~~

### 3. 验证网页

保持终端运行，在**运行服务的电脑**上打开 [音频水印对比实验台](http://127.0.0.1:8076/)。右上角应出现设备类型和“20000 步”。点击 **答辩演示**，等待下方出现两张结果卡。按 `Ctrl+C` 可停止当前终端中的服务。

固定示例使用验证集曲目 `001893`，先右移 32,000 点（约 0.73 秒），再做线性淡入淡出。程序每次重新执行嵌入、处理和提取。此前实测读对的位数为左侧原始复现 **49/100**、上方仅同步 **99/100**、右侧同步加补偿 **100/100**。这是单曲结果，不能代表整个测试集。

## 使用自己的音频

对比页支持 WAV、MP3、FLAC，单声道或双声道，采样率 8–96 kHz，文件不超过 16 MiB。建议使用 12–29 秒的非静音片段（本机 MP3 解码允许 50 毫秒的时长误差）。系统转为 44.1 kHz 单声道后，只取前 500,000 点（约 11.34 秒）。**下载的 WAV 只包含这段音频。**

1. **添加水印**　点击“上传音频”或“加载示例音乐”。展开“查看或编辑 100 位水印”，保存当前序列，或手动填写恰好 100 个 0 和 1。选“无处理”，点击“运行实时对比”。“无处理”仍然嵌入水印，只跳过后续剪辑。
2. **保存并读回**　下载右侧的 `A074-combined.wav`，把这个文件重新上传，点击页面底部“读取当前音频”。对照之前保存的序列检查结果。若下载的是左侧 `A074-base.wav`，请在[原版嵌入与提取](http://127.0.0.1:8076/classic)页面上传并选“仅从所选文件提取”。两种布局需要各自的解码流程。
3. **测试剪辑影响**　重新选择原音乐，保持同一串水印，依次试“仅偏移”“仅淡入淡出”“组合处理”。可拖动偏移滑块、更换音量曲线或调整处理顺序。每次修改后点击“运行实时对比”。“答辩演示”会替换当前音乐、水印和参数。

青色波形表示原音乐，黄色曲线表示设定的音量包络及移位补零区。绿色方格表示提取正确，红色表示误码。嵌入 SNR 在剪辑前计算，播放器和下载文件对应剪辑后实际用于提取的 16 位 PCM WAV。

**盲提取的限制**　独立读取时无需提供原水印或偏移量。模型对未嵌入水印的音频也会输出 100 位预测，单靠预测结果无法判断水印是否存在或证明版权归属。

## 百首测试结果

正式训练使用 FMA Small 中的 2,000 首音乐，验证集和测试集各 100 首，按艺人隔离。每个条件共比较 10,000 位。**位准确率**统计正确位的比例，**完整恢复**要求一首音乐的 100 位全部正确。

| 测试条件 | 原始复现 | 仅时间同步 | 同步加补偿 | 同步加补偿完整恢复 |
|---|---:|---:|---:|---:|
| 无处理 | 99.97% | 99.55% | 99.47% | 99/100 |
| 右移 32,000 点 | 49.58% | 99.50% | 99.50% | 99/100 |
| 线性淡入淡出 | 91.43% | 98.98% | 99.55% | 99/100 |
| 先右移 32,000 点，再线性淡入淡出 | 49.27% | 96.82% | 99.53% | 99/100 |
| 组合剪辑后转 MP3，128 kbps | 47.97% | 99.38% | 99.36% | 91/100 |
| 裁去开头 2 秒 | 50.51% | 50.49% | 50.36% | 0/100 |

前四行来自 [淡入淡出消融实验](runs/fade100/test.csv)，后两行来自 [剪辑实验](runs/edit100/summary.csv)。批量实验使用浮点音频，网页会回读导出的 WAV。测试曲目、消息和评分路径不同，单曲结果可能与表格不同。

两项改进共用同一份神经网络权重。同步方案在两端各预留 70,000 点并加入同步序列，通过互相关估计偏移。补偿方案根据同步信号估计音量变化，再调整解码输入。原版音频需要重新嵌入才能使用改进布局。

在偏移叠加线性淡入淡出的条件下，补偿让位准确率从 96.82% 提高到 99.53%。无处理时原始复现表现更好。裁去 2 秒已超过约 ±1.59 秒的同步搜索范围，也可能损失部分消息。剪辑实验模拟音轨编辑，未验证真实平台分发。改进复测沿用了发现问题的测试集，仍需用新曲目验证泛化能力。

## 检查与复现实验

### 离线查看与重新汇总

完整项目中，下载后用浏览器打开下列 HTML 文件即可查看已有结果。GitHub 文件预览可能只显示源码。

| 实验 | 离线结果 | 主要代码 |
|---|---|---|
| 论文单项和组合处理对照 | [原始复现](runs/test100/report.html) | `test100_eval.py` |
| 时间偏移诊断与盲同步 | [同步实验](runs/sync100/report.html) | `sync_frame.py`、`sync_eval.py` |
| 不同音量曲线与处理顺序 | [补偿实验](runs/fade100/report.html) | `fade_frame.py`、`fade_eval.py` |
| 裁剪、片头、音量与转码 | [逐曲误码分析](runs/edit100/report.html) | `edit_eval.py`、`edit_inspector.html` |

以下命令均在 `algorithms/a074/` 目录执行。Windows PowerShell 先运行 `$env:Path = "$PWD\.venv\Scripts;$env:Path"`，Linux 先运行 `source .venv/bin/activate`。第一条命令运行单元测试。后四条读取已保存的预测，重建对应统计表与网页，覆盖同名汇总文件。

~~~bash
python -m unittest discover -v
python summarize_test100.py
python summarize_sync.py
python summarize_fade.py
python summarize_edit.py
~~~

### 重新运行批量评测

批量脚本需要 CUDA。请用与显卡驱动匹配的 PyTorch，原实验使用 2.8.0+cu126。用 `python -c "import torch; print(torch.cuda.is_available())"` 检查，结果应为 `True`。CPU 用户可运行网页和查看已有报告。

从 [FMA 官方项目](https://github.com/mdeff/fma) 下载 `fma_small.zip`，将下方路径换成实际位置。仅评测需恢复 100 首验证音乐及 100 首测试音乐。恢复脚本按 [曲目清单](data/fma2200/manifest.json) 检查 SHA-256，遇到不匹配的文件会停止。`fetch_esc.py` 需联网下载六类 ESC-50 环境声。

**请在项目副本里按以下顺序运行**，避免覆盖原始预测。部分脚本会检查前序实验的结果。

~~~bash
python restore_fma.py "D:/datasets/fma_small.zip" --eval-only
python fetch_esc.py
python test100_eval.py
python sync_eval.py validation
python sync_eval.py test
python fade_eval.py validation
python fade_eval.py test
python edit_eval.py
~~~

完成后再执行上面的四个汇总脚本。已有评测音频时，可用 `python restore_fma.py --eval-only` 单独校验。原实验按种子 151274 加曲目序号生成消息。已知偏移的对齐结果只用于诊断，不计入盲提取成绩。

### 重新训练

`model.py` 定义水印网络，`audio_data.py` 负责音频预处理，`train.py` 实现训练步骤，`night.py` 和 `retrain.py` 负责正式训练及断点恢复。正式阶段每轮 2,000 步，共 10 轮。原训练记录见 [训练日志](runs/night_2000/train.jsonl) 和 [验证日志](runs/night_2000/validation.jsonl)。

恢复完整数据并从先导权重开始训练需要 CUDA。默认输出目录为 `runs/retrained`，再次运行会从其中的 `resume.pt` 恢复。

~~~bash
python restore_fma.py "D:/datasets/fma_small.zip"
python retrain.py
~~~

如需从随机初始化开始，先恢复完整数据，再按以下顺序运行。使用新的输出目录，保留原始权重。

~~~bash
python restore_fma.py "D:/datasets/fma_small.zip" --pilot
python train.py --data data/pilot/training --validation data/pilot/validation --samples 500000 --batch 1 --steps 480 --warmup 96 --interval 96 --recompute --device cuda --seed 74 --out runs/new_pilot
python retrain.py --initial runs/new_pilot/best.pt --out runs/from_scratch
~~~

## 华为云部署与访问

演示环境为华为云 Flexus X，4 vCPU、8 GiB 内存、Ubuntu 22.04 和 PyTorch 2.8.0+cpu。独立网页由 `demo.py` 提供，`compare.py` 调用模型做对比推理。训练和批量评测在本机完成。

统一前端和 A074 接口由 a074-course 服务提供，独立实验台由 a074 服务提供。两个服务使用同一份 20,000 步权重，分别监听服务器回环地址的 8078 和 8076 端口。有服务器访问权限的用户可将下方私钥路径、用户名和主机地址替换为自己的信息，在本机终端建立 SSH 隧道。

~~~bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -i "私钥路径" -L 127.0.0.1:15173:127.0.0.1:8078 -L 127.0.0.1:18076:127.0.0.1:8076 用户名@服务器地址
~~~

保持隧道窗口开启，在同一台电脑上访问 [统一前端 A074](http://127.0.0.1:15173/#/methods/a074) 或 [独立实验台](http://127.0.0.1:18076/)。断开隧道后该地址失效。组外用户可直接运行本机版，无需服务器凭据。

云端构建的 A074 配置通过本机 15173 端口的 /process 上传音频并获取结果。仓库保留本机开发配置（前端 5173、接口 8078），运行方法见[项目首页](../../README.md)。

## 常见问题

| 现象 | 排查方法 |
|---|---|
| 找不到 `best.pt` | 检查解压层级，确认 `runs/night_2000/best.pt` 存在。先导权重与正式权重不能互换。 |
| 启动窗口一闪而过或缺少模块 | 在项目目录打开终端，用下方命令直接启动以查看报错。确认安装依赖与启动使用同一个 Python。 |
| 浏览器无法访问 | 确认终端没有退出。访问 [本机服务状态](http://127.0.0.1:8076/info)，应看到 `step` 为 20000、`sample` 为 true。使用云端时另检查 SSH 隧道。 |
| 没有“答辩演示”或“加载示例音乐” | 确认 [001893.mp3](data/fma2200/validation/001893.mp3) 存在并刷新页面。 |
| 上传失败 | 检查时长、大小及声道数。MP3 解码失败可先转为 WAV。批量 MP3 实验要求 libsndfile 支持恒定码率，原环境为 1.2.2。 |
| 分数与示例不同 | 点击“答辩演示”恢复固定输入，检查权重和音频。重跑批量实验时同时核对软件版本、输入哈希及前序预测。 |

若默认端口被占用或 GPU 启动失败，可在 Windows PowerShell 改用 CPU 和端口 8077，然后打开 [备用地址](http://127.0.0.1:8077/)。

~~~powershell
.\.venv\Scripts\python.exe demo.py runs/night_2000/best.pt --device cpu --port 8077 --open
~~~

## 数据与许可

示例为 FMA Small 验证集曲目 001893，Tommy Jay 的 *Memories*。原始片段依据元数据标注的 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 用于非商业课程演示。处理时转为单声道并截取前 500,000 点，衍生音频沿用相同许可。其余音乐按清单中的各自许可使用。环境声来自 [ESC-50](https://github.com/karoldvl/ESC-50)。
