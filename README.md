# 第A051组：基于 NMR 感知损失的音频水印复现

## 1. 项目与来源

|项目|内容|
|---|---|
|组号与成员|A051；李石屹（1320241091），独立负责方法复现、训练、实验、前端接入和部署|
|GitHub 用户名|[`dthu7b8a-design`](https://github.com/dthu7b8a-design)|
|本组仓库与分支|[Fork 仓库](https://github.com/dthu7b8a-design/algorithm_research_frontend)；[`group_a051_submission`](https://github.com/dthu7b8a-design/algorithm_research_frontend/tree/group_a051_submission)|
|方法 ID|`group_a051_nmr_watermark`|
|论文|[Noise-to-mask Ratio Loss for Deep Neural Network based Audio Watermarking](https://arxiv.org/abs/2408.15553)，Moritz 等，2024|

本组自行实现网络、MSE/NMR 损失、训练和推理，不使用作者预训练权重。统一前端来自[课程仓库](https://github.com/lym-lab/algorithm_research_frontend)；PEAQ 使用[Kabal MATLAB 参考实现](https://github.com/sungminlee114/PEAQ_matlab/tree/8e122bde101eb476f6b4374725d192810583b840)，原参考源码不打包。训练数据为 [FMA](https://github.com/mdeff/fma)，独立测试数据为 [RWC](https://zenodo.org/records/17177919)；原始音乐不进入 Git。

## 2. 方法、接口与参数

音频转为 44.1 kHz 单声道、按 48,640 个采样点分块，经过 STFT、四层 U-Net 嵌入、iSTFT 后再做 STFT，从实际生成波形提取 256 或 512 位消息。训练搜索为 2 种位数 × 2 种损失 × 5 个失真权重 × 3 个种子，共 60 个候选及 12 份共享预热；仅依据验证集选出 MSE256、NMR256、MSE512、NMR512，RWC 不参与选模。[算法源码](algorithms/group_a051_nmr_watermark/README.md)、[方法配置](public/methods/group_a051_nmr_watermark.json)和[方法索引](public/methods/index.json)均在本分支。

|字段|类型与必填状态|默认值与范围|含义|
|---|---|---|---|
|`input_file`|音频文件，必填|单个 WAV、FLAC 或 MP3，最多 20 MiB、原音频 180 秒|待嵌入的原音频或待提取的水印音频；提取允许保留嵌入时补零的最后一块|
|`operation`|下拉选择，字符串，必填|默认 `embed`；`embed` / `extract`|嵌入或独立提取|
|`model`|下拉选择，字符串，必填|默认 `NMR256`；`MSE256`、`NMR256`、`MSE512`、`NMR512`|提取须使用嵌入时的模型|
|`message`|多行文本，字符串，可选|默认空字符串；填写时为对应模型的 256 / 512 位 0/1，前端最多 512 字符|嵌入留空随机生成消息；提取留空只输出比特，填写已知消息时计算 BER|

接口为 `POST /process`，`multipart/form-data` 包含 `input_file`、`method_id=group_a051_nmr_watermark` 和 JSON 字符串 `parameters`。嵌入返回实际保存的浮点 WAV、波形差值图和结果 JSON；提取返回逐块消息、概率及可选 BER。`GET /health` 为健康检查。限制和错误处理见[服务源码](algorithms/group_a051_nmr_watermark/nmr_watermark/service.py)。

|输出|文件类型|含义|
|---|---|---|
|`watermarked.wav`|44.1 kHz 单声道 FLOAT WAV|实际保存的水印音频，包含最后一个补零块|
|`comparison.png`|PNG|原始与水印波形、两者差值，仅在嵌入时生成|
|`result.json`|JSON|嵌入时记录消息、模型和重读保存文件后的 BER；提取时记录逐块比特、概率和可选 BER|

## 3. 安装、权重与运行

本地训练环境：Windows、Python 3.10.8、PyTorch 2.6.0+cu124、RTX 4060 Laptop；前端 Node.js 24.20.0、npm 11.19.0。CPU 推理已在华为云 Ubuntu 22.04、2 核 4 GiB 验证。依赖见[Python 项目声明](algorithms/group_a051_nmr_watermark/pyproject.toml)和[Windows 版本记录](algorithms/group_a051_nmr_watermark/requirements-windows.lock)。

正式推理权重：[百度网盘下载](https://pan.baidu.com/s/1Up4Oj6X4ygaFuLUG4gq2dA?pwd=s2ih)，提取码 `s2ih`；ZIP 大小 290,092,794 字节，SHA-256 为 `6e4dc78f8c5ec12cccf0ec4a1d13668ee7b8a8dd0f5c5d7485b6f6c6d0b097e3`。包内有四个模型、`selected.json`、`SHA256SUMS.txt` 和说明；解压后的 `weights/` 放在算法目录。权重不进入 Git，只加载可信来源的检查点。

### 3.1 本地安装与服务启动

准备 Git、Node.js（本项目已验证 24.20.0）和 Python 3.10。先在仓库根目录执行：

```bash
git clone https://github.com/dthu7b8a-design/algorithm_research_frontend.git
cd algorithm_research_frontend
git switch group_a051_submission
npm ci
cd algorithms/group_a051_nmr_watermark
```

Windows PowerShell 中创建并激活独立环境：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

若 PowerShell 的脚本策略不允许激活，可在同一算法目录用 CMD 执行 `py -3.10 -m venv .venv`、`.venv\Scripts\activate.bat`，再继续下面的 Python 命令。Ubuntu / Linux 对应为：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

激活后安装 CPU 推理环境（不需要 CUDA）：

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

若要复现本项目的 CUDA 12.4 训练环境，在安装其他依赖前，将上面第一条安装命令替换为 `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`；CPU 推理与 CUDA 训练二选一。安装方式参考 [PyTorch 2.6.0 官方版本说明](https://pytorch.org/get-started/previous-versions/#v260)。CPU 推理曾在华为云 2 核、4 GiB 内存实例验证，训练使用 RTX 4060 Laptop；这不是对重新训练最低资源的保证。

将下载包中的 `weights/` 解压到当前算法目录，确认 `weights/selected.json` 与四个 `.pt` 文件同在该目录后执行：

```bash
python -m nmr_watermark.verify_weights weights/selected.json
python -m nmr_watermark.service --port 7862
```

校验成功应显示 `All four weight checksums verified`；服务地址为 `http://127.0.0.1:7862`，访问 `/health` 应返回 `status=ok` 和四个模型名称。

### 3.2 前端与第一次文件处理

另开终端回到仓库根目录，执行：

```bash
node scripts/configure_a051.mjs http://127.0.0.1:7862/process
npm run dev
```

打开终端打印的前端地址，在方法集合中选择 A051；也可在地址后加 `/#/methods/group_a051_nmr_watermark`。配置脚本会将本地方法 JSON 的接口地址改为本机服务；需要恢复华为云接口时，在仓库根目录执行 `node scripts/configure_a051.mjs https://a051.119-8-40-242.sslip.io/process`，部署前重新构建。

点击“用样例试一试”载入[三秒合成输入](public/samples/group_a051_nmr_watermark/input.wav)及固定消息参数，使用 `operation=embed`、`model=NMR256`、`message=01` 重复 128 次（共 256 位），点击“开始处理”。完成后可试听并下载 WAV、PNG 和 JSON；此样例的 `ber_after_save` 为 0。再上传刚下载的 WAV，选择 `operation=extract`、`model=NMR256` 并填写同一消息，检查提取 JSON 中的 `ber` 是否与保存后相同。256 / 512 是消息位数，不能把 256 位消息直接用于 512 位模型。

公开的 [NMR256 输入输出样例](public/samples/group_a051_nmr_watermark/)包含原音频、[真实输出 WAV](public/samples/group_a051_nmr_watermark/NMR256_output.wav)、[差值图](public/samples/group_a051_nmr_watermark/NMR256_comparison.png)和[结果 JSON](public/samples/group_a051_nmr_watermark/NMR256_result.json)；四模型均可通过接口实际处理。线上演示：[华为云方法页](https://a051.119-8-40-242.sslip.io/#/methods/group_a051_nmr_watermark)及[健康接口](https://a051.119-8-40-242.sslip.io/health)。

需要离线文件推理时，在已激活环境的算法目录运行 `python -m nmr_watermark.cli embed weights/NMR256.pt ../../public/samples/group_a051_nmr_watermark/input.wav outputs/demo.wav`，消息留空将随机生成并记录在 `outputs/demo.json`；运行 `python -m nmr_watermark.cli extract weights/NMR256.pt outputs/demo.wav` 可打印逐块提取消息。

### 3.3 结果位置、取消与清理

本地 HTTP 结果保存在算法目录的 `outputs/service/<任务ID>/`，通过页面结果卡片下载。上传原文件在解码后删除；生成结果保留 24 小时，并在后续处理请求中清理过期任务，并非到时立即由定时任务删除。点击“取消等待”只停止前端等待，服务器继续当前任务。需要手动清理时，先停止服务，再删除 `outputs/service/` 中对应的任务子目录；不要删除权重目录。

CPU 服务串行处理请求，长音频可能需要等待；本次云端三秒样例嵌入约 1.5–1.6 秒，不能据此承诺长音频耗时。服务说明与配置限制以方法 JSON 为准。

### 3.4 云端部署

云端配置见 [Dockerfile](Dockerfile.a051)、[Compose](compose.a051.yaml)和[HTTPS 代理](Caddyfile.a051)。新实例需重新配置域名和证书，并在仓库根目录放置 `weights/` 后执行 `docker compose -f compose.a051.yaml up --build -d`。现有实例已完成四模型公网往返及整机重启后恢复验证。

Compose 将结果写入仓库根目录的 `outputs/cloud/tasks/`，使用与本地服务相同的 24 小时保留和后续请求清理规则；代理证书数据另存在 `outputs/caddy-data/` 与 `outputs/caddy-config/`。当前地址为课程演示实例，验收前应再次检查 `/health`，不承诺长期在线。

## 4. 结果与案例

RWC 独立测试为 100 首作品、每首 30 段，四模型使用相同的 3,000 段。BER/SNR/NMR 使用全部片段；PEAQ 对相同 30 段返回未定义值，ODG 只在共同有效的 2,970 段计算，不填补缺失分数。

|模型|BER（%）|SNR（dB）|NMR（dB）|ODG|
|---|---:|---:|---:|---:|
|MSE256|0.0116|16.2904|21.6550|-2.0729|
|NMR256|0.0277|20.0385|-15.6306|-0.3267|
|MSE512|0.2676|15.1337|21.6166|-2.1326|
|NMR512|0.2275|16.0659|-13.7145|-0.4594|

最终结果：[模型对比 CSV](docs/a051/results/comparison.csv)、[PEAQ 有效样本](docs/a051/results/peaq_cohort.json)、[SNR 图](docs/a051/results/snr_values.png)、[ODG 图](docs/a051/results/odg_values.png)、[掩蔽与噪声案例图](docs/a051/results/mask_noise.png)及[案例参数](docs/a051/results/case.json)。详细统计和复现假设见[项目报告](docs/a051/李石屹1091_基于NMR感知损失的音频水印复现.docx)。NMR 模型在本次测试中改善客观音质，但 NMR256 的 BER 高于 MSE256；不声称与作者未公开实现的数值完全一致。

## 5. 验证、限制与交付材料

仓库根目录运行 `npm test` 和 `npm run build`；算法目录运行 `python -m pytest -q`。取得正式权重后可运行 `python -m scripts.validate_service` 检查真实文件往返。当前实现没有自动同步、纠错、水印存在性检测或抗裁剪/转码保证；没有真人主观听评分数，PEAQ 不能代替听评。服务结果保留 24 小时；三秒合成样例用于验证流程，不代表完整 RWC 性能。

2026-12-12 核查结果：

|检查|实际结果与范围|
|---|---|
|算法 `pytest -q -rs`|27 通过、1 跳过；跳过项依赖未随源码提交的本地数据|
|前端 `npm test`|7 通过|
|前端 `npm run build`|生产构建通过|
|本地正式权重服务（ASGI multipart 测试）|四模型实际嵌入、读取结果文件并重新上传独立提取，提取 BER 与保存后 BER 一致；此项使用本地测试客户端|
|云端页面与接口|外部浏览器实测四模型嵌入，均返回 WAV、PNG、JSON；缺少输入、消息长度错误时有明确提示。本次云端下载后重传受工具能力限制未复测，既有公网往返记录不等同于本次实测|
|实验结果|四模型各 3,000 段 BER/SNR/NMR 及共同有效 2,970 段 ODG 已从原始 CSV 复算，与提交的结果表一致|

本地正式权重文件往返使用固定 `01` 消息的三秒合成音频：MSE256、NMR256 的 BER 为 0，MSE512 约 0.0651%，NMR512 约 2.2786%。误码随模型和消息变化，处理完成不等于任意输入均能零误码恢复。

- [项目报告（DOCX）](docs/a051/李石屹1091_基于NMR感知损失的音频水印复现.docx)
- [九分钟汇报 PPT（ppt-master 版）](docs/a051/李石屹1091_A051九分钟汇报_pptmaster.pptx)
- [逐页汇报讲稿（Word）](docs/a051/李石屹1091_A051九分钟汇报讲稿_pptmaster.docx)
- [课程算法提交指南](docs/算法提交指南.md)与[接口规范](docs/算法接入规范.md)

成果通过[原 PR #2](https://github.com/lym-lab/algorithm_research_frontend/pull/2)提交，并按课程指南保持打开。
