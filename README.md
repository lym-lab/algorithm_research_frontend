# 第 A042 组：基于时序解码的音频水印鲁棒性和多消息恢复研究

同一段声音里交替写入两条消息，经过滤波或片头编辑后，还能把两条消息都读出来吗？本组在冻结的 WavMark 上训练了时序解码器，并在接收端增加起点校正。**第一次体验**：按下文启动本机服务和前端，在「音频水印时序解码与起点校正」里点「用样例试一试」→「开始处理」。默认样例共 32 位，可试听处理前后的声音，也可下载逐位对照。

- 方法 ID：`group_a042_watermark` · [本组 Fork](https://github.com/kimio-hub/algorithm_research_frontend) · 提交分支 `group_A042_submission` · [方法配置](public/methods/group_a042_watermark.json) · [目录索引](public/methods/index.json)
- 邓子杰（[kimio-hub](https://github.com/kimio-hub)）：论文复现、模型训练与评估、起点校正实验、平台接口与部署。
- 胡奕晴（[pitaya0801](https://github.com/pitaya0801)）：ESC-50 环境声实验、演示页面与操作验证、答辩材料与扩展实验讲解。

## 1. 方法、来源和实现范围

依据 Xuanye Wang 等（2026）的 [No Time to Collapse: Unlocking Robustness and Multiplexed Capacity in Frozen Audio Watermarkers](https://arxiv.org/abs/2609.29737)，仅复现 WavMark 路线。基础系统为 Guangyu Chen 等的 [WavMark](https://github.com/wavmark/wavmark)，依赖 [wavmark 0.0.3](https://pypi.org/project/wavmark/0.0.3/)（代码 MIT，基座权重遵守上游条款）。课程训练规模与论文不同，不声称复现全文数值。

1. **保留逐秒证据。** [冻结模型](algorithms/group_a042_watermark/timecollapse/watermarkers.py) 每秒给出 16 个同步分数和 16 个消息分数。[特征构造](algorithms/group_a042_watermark/timecollapse/data.py) 保留连续值并补充统计量和双消息时隙特征，而非先做硬判决再投票。
2. **时序恢复。** [MLP 和四层 Conformer](algorithms/group_a042_watermark/timecollapse/model.py) 联合建模多个窗口，用一个或两个查询分别读出 16 位消息。双消息约定每 2 秒切换一次，按 A、B、A、B 排列。与原生滑窗、固定网格对照时，三种读法使用同一条受扰波形。
3. **本组扩展。** [V2 起点校正](algorithms/group_a042_watermark/timecollapse/sync_guard_receiver.py) 只考察以连续数字零开头的候选位置。中间 6 个窗口中，候选至少有 3 窗同步位全部匹配，且比原点多至少 2 窗才移位。[四种片头](algorithms/group_a042_watermark/timecollapse/scenes.py) 用于区分后插静音与原有停顿。
4. **平台接入。** [HTTP 服务](algorithms/group_a042_watermark/api.py) 在本机运行 [真实推理](algorithms/group_a042_watermark/timecollapse/demo_service.py) 和 [起点对照](algorithms/group_a042_watermark/timecollapse/origin.py)。本分支包含可独立推理的源码和测试，不依赖原课程私仓、训练语料或远程 GPU，不包含完整训练环境。

## 2. 安装与权重

已验证环境：Windows x64、Python 3.11.14、Node.js 22.20.0、Intel Core i7-14650HX、PyTorch 2.4.1 CPU。按 [requirements.txt](algorithms/group_a042_watermark/requirements.txt) 安装。下列 PowerShell 命令均在**本分支仓库根目录**执行。若本机已有兼容 Python 3.11，可用其路径替代 `py -3.11`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r algorithms/group_a042_watermark/requirements.txt
npm install
```

**自训权重：** [从百度网盘下载 A042-时序解码器权重.zip](https://pan.baidu.com/s/1HcuYXA9b_mZIzuKytZXeEg?pwd=fmdf)（提取码：`fmdf`，约 11 MiB）。将 ZIP 原样放在仓库根目录。包内只有两个推理解码器和 SHA-256 清单，不含训练数据或第三方基座。

**压缩包 SHA-256：** `6a306994cf245c56487ed042d4e2c3862cdecabcfed44d47785a7b0da5f1e198`。可用 `Get-FileHash -LiteralPath .\A042-时序解码器权重.zip` 核对。确认一致后，执行下列命令解压并从 [WavMark 固定版本](https://huggingface.co/M4869/WavMark/tree/0ad3c7b74f641bddb61f6b85cdf2de0d93a5bfef) 单独下载基座。

```powershell
Expand-Archive -LiteralPath .\A042-时序解码器权重.zip -DestinationPath .\algorithms\group_a042_watermark
curl.exe -fL "https://huggingface.co/M4869/WavMark/resolve/0ad3c7b74f641bddb61f6b85cdf2de0d93a5bfef/step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl" -o algorithms/group_a042_watermark/models/wavmark.pkl
Get-FileHash .\algorithms\group_a042_watermark\models\* -Algorithm SHA256 | Format-List
```

三个文件均置于 `algorithms/group_a042_watermark/models/`。服务加载前校验 SHA-256，校验不符请重新下载，不要修改代码里的摘要。

| 文件 | SHA-256 |
|---|---|
| single.pt | `884887168aef23607ab3b9fad8f4588c7d386bf16e2114268f20736197fec803` |
| multiplex.pt | `96d1e050a1709179222f0338d553379350790629594cef3ae1d602225b54f5dd` |
| wavmark.pkl | `7a3d873d115c2c644685fb4cf109bdb299718296b88c871d3cf1c8e4cbc13144` |

## 3. 启动和第一次处理

终端一运行以下命令。保持单进程：结果按请求保存在服务内存中。

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir algorithms/group_a042_watermark --host 127.0.0.1 --port 8042 --no-access-log
```

打开 [健康检查](http://127.0.0.1:8042/health)，`missing_files` 应为空（这里只检查存在性，首次处理时才加载模型）。终端二运行：

```powershell
npm run dev -- --port 5173 --strictPort
```

进入 [A042 方法页](http://127.0.0.1:5173/#/methods/group_a042_watermark)，加载样例并保留默认参数。处理后可试听「仅嵌入水印」和「处理后音频」，下载 JSON 检查 `messages` 内的真值、预测值和误码率。再把任务切换为「起点校正」，保留 160 ms 重新处理，比较前插零和原停顿两行。仅查看静态样例不需要启动 Python。

## 4. 接口与参数

`POST http://127.0.0.1:8042/process` 使用 multipart 表单：`method_id` 为上述 ID，`audio` 为一个 WAV 文件，`parameters` 为 JSON 字符串。单/双声道、8–96 kHz、最长 120 秒、最多 20 MiB；内部统一为 16 kHz 单声道。请只上传自己有权使用的音频。

| 参数 | 默认值 | 含义 |
|---|---|---|
| task | multiplex | single 取前 5 秒、multiplex 取前 8 秒，短音频补零；origin 需要至少 8 秒，不补零 |
| message_a | 1011001010100110 | 16 位二进制字符串，单消息或 A |
| message_b | 0100110101011001 | 双消息 B，同为 16 位；非双消息任务保留默认值 |
| attack | median | 单/双消息可选 none 或 [11 种扰动](algorithms/group_a042_watermark/timecollapse/attacks.py) 之一，包括中值滤波、均值平滑、粉红噪声等 |
| delay_ms | "160" | 起点实验片头长度，字符串 "80"、"160" 或 "320"；前插后截去等长尾部 |
| seed | 42 | 0 至 4294967295 的整数；控制扰动参数和起点实验的随机消息 |

- 单/双消息返回 `processed.wav`、`result.json` 及有扰动时的 `watermarked.wav`。未检出时对应比特和 BER 为 null，不按零误码计。双消息须两条都正确才算联合完整恢复。
- 起点实验自行生成消息和片头，不使用 A、B 及 attack 的值，仅返回 JSON。按 `origin0 / v1_blind / v2_guard` 读取三种策略的 `correct_bits_out_of_32`，`selected_samples` 为 V2 实际移动的采样点数。
- 服务仅供本机使用，允许本机 5173 和 4173 端口跨域。一次处理一条，忙时返回 429。本机两轮实测每次约 36–78 秒，受硬件和负载影响。取消前端等待不会停止正在进行的 CPU 运算；临时上传在处理时关闭和清理，内存结果最多保留最近 8 组，15 分钟后或服务退出即失效。

## 5. 样例与验证

[8 秒合成元音](public/samples/group_a042_watermark/input.wav) 不含真人录音。默认中值滤波宽度为此次种子抽到的 3 个采样点，见 [实际输出 WAV](public/samples/group_a042_watermark/processed.wav) 和 [完整解码结果](public/samples/group_a042_watermark/result.json)。本次双消息三种读法均为 32/32；单消息则为原生 16/16、网格 15/16、时序 16/16。这里是单条样例，不是测试集准确率。

同一输入改选起点对照，160 ms、种子 42。前插数字零后，原点读对 20 位，V2 移动 2560 个采样点，读对 32 位。原有停顿时，盲移读对 31 位，V2 不移，保持 32 位。非零底噪片头下三种读法都只有 20 位，不能据此认为能处理任意偏移。

```powershell
npm test
npm run build
node scripts/verify_a042.mjs
```

本机已通过 8 项测试、生产构建和两轮真实接口联调。最后一项需要先启动本机接口：[真实联调脚本](scripts/verify_a042.mjs) 使用平台自身的 [请求函数](src/services/algorithms.js)，覆盖三种任务、五个异常输入、跨域与结果下载。其他入口：[样例一致性测试](tests/a042.test.js) · [平台使用说明](docs/使用说明.md) · [接入规范](docs/算法接入规范.md) · [自查清单](docs/接入自查清单.md)。
