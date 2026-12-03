# 第A051组：基于 NMR 感知损失的音频水印复现

## 1. 项目与来源

|项目|内容|
|---|---|
|组号与成员|A051；李石屹（1320241091），独立负责方法复现、训练、实验、前端接入和部署|
|方法 ID|`group_a051_nmr_watermark`|
|论文|[Noise-to-mask Ratio Loss for Deep Neural Network based Audio Watermarking](https://arxiv.org/abs/2408.15553)，Moritz 等，2024|

本组自行实现网络、MSE/NMR 损失、训练和推理，不使用作者预训练权重。统一前端来自[课程仓库](https://github.com/lym-lab/algorithm_research_frontend)；PEAQ 使用[Kabal MATLAB 参考实现](https://github.com/sungminlee114/PEAQ_matlab/tree/8e122bde101eb476f6b4374725d192810583b840)，原参考源码不打包。训练数据为 [FMA](https://github.com/mdeff/fma)，独立测试数据为 [RWC](https://zenodo.org/records/17177919)；原始音乐不进入 Git。

## 2. 方法、接口与参数

音频转为 44.1 kHz 单声道、按 48,640 个采样点分块，经过 STFT、四层 U-Net 嵌入、iSTFT 后再做 STFT，从实际生成波形提取 256 或 512 位消息。训练搜索为 2 种位数 × 2 种损失 × 5 个失真权重 × 3 个种子，共 60 个候选及 12 份共享预热；仅依据验证集选出 MSE256、NMR256、MSE512、NMR512，RWC 不参与选模。[算法源码](algorithms/group_a051_nmr_watermark/README.md)、[方法配置](public/methods/group_a051_nmr_watermark.json)和[方法索引](public/methods/index.json)均在本分支。

|项目|含义|
|---|---|
|`input_file`|WAV、FLAC 或 MP3，最多 20 MiB、180 秒|
|`operation`|`embed`（嵌入）或 `extract`（独立提取）|
|`model`|`MSE256`、`NMR256`、`MSE512`、`NMR512`；提取须使用嵌入时的模型|
|`message`|留空或对应长度的 0/1 序列；提取时填写已知消息可计算 BER|

接口为 `POST /process`，`multipart/form-data` 包含 `input_file`、`method_id=group_a051_nmr_watermark` 和 JSON 字符串 `parameters`。嵌入返回实际保存的浮点 WAV、波形差值图和结果 JSON；提取返回逐块消息、概率及可选 BER。`GET /health` 为健康检查。限制和错误处理见[服务源码](algorithms/group_a051_nmr_watermark/nmr_watermark/service.py)。

## 3. 安装、权重与运行

本地训练环境：Windows、Python 3.10.8、PyTorch 2.6.0+cu124、RTX 4060 Laptop；前端 Node.js 24.20.0、npm 11.19.0。CPU 推理已在华为云 Ubuntu 22.04、2 核 4 GiB 验证。依赖见[Python 项目声明](algorithms/group_a051_nmr_watermark/pyproject.toml)和[Windows 版本记录](algorithms/group_a051_nmr_watermark/requirements-windows.lock)。

正式推理权重：[百度网盘下载](https://pan.baidu.com/s/1Up4Oj6X4ygaFuLUG4gq2dA?pwd=s2ih)，提取码 `s2ih`；ZIP 大小 290,092,794 字节，SHA-256 为 `6e4dc78f8c5ec12cccf0ec4a1d13668ee7b8a8dd0f5c5d7485b6f6c6d0b097e3`。包内有四个模型、`selected.json`、`SHA256SUMS.txt` 和说明；解压后的 `weights/` 放在算法目录。权重不进入 Git，只加载可信来源的检查点。

```bash
git clone https://github.com/dthu7b8a-design/algorithm_research_frontend.git
cd algorithm_research_frontend
git switch group_a051_submission
npm ci
cd algorithms/group_a051_nmr_watermark
python -m venv .venv
# 激活虚拟环境，并按 CPU/GPU 安装 PyTorch 2.6.0 后：
pip install -e .
python -m nmr_watermark.verify_weights weights/selected.json
python -m nmr_watermark.service --port 7862
```

另开终端回到仓库根目录，运行 `node scripts/configure_a051.mjs http://127.0.0.1:7862/process` 和 `npm run dev`。在页面选择 A051 方法，上传[合成输入](public/samples/group_a051_nmr_watermark/input.wav)，选择 NMR256 嵌入、下载 WAV，再重新上传下载文件提取。公开的 [NMR256 输入输出样例](public/samples/group_a051_nmr_watermark/)包含原音频、真实输出 WAV、[差值图](public/samples/group_a051_nmr_watermark/NMR256_comparison.png)和[结果 JSON](public/samples/group_a051_nmr_watermark/NMR256_result.json)；四模型均可通过接口实际处理。线上演示：[华为云方法页](https://a051.119-8-40-242.sslip.io/#/methods/group_a051_nmr_watermark)及[健康接口](https://a051.119-8-40-242.sslip.io/health)。

云端配置见 [Dockerfile](Dockerfile.a051)、[Compose](compose.a051.yaml)和[HTTPS 代理](Caddyfile.a051)。新实例需重新配置域名和证书，并在仓库根目录放置 `weights/` 后执行 `docker compose -f compose.a051.yaml up --build -d`。现有实例已完成四模型公网往返及整机重启后恢复验证。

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

- [项目报告（DOCX）](docs/a051/李石屹1091_基于NMR感知损失的音频水印复现.docx)
- [九分钟汇报 PPT（ppt-master 版）](docs/a051/李石屹1091_A051九分钟汇报_pptmaster.pptx)
- [逐页汇报讲稿（Word）](docs/a051/李石屹1091_A051九分钟汇报讲稿_pptmaster.docx)
- [课程算法提交指南](docs/算法提交指南.md)与[接口规范](docs/算法接入规范.md)

成果通过[原 PR #2](https://github.com/lym-lab/algorithm_research_frontend/pull/2)提交，并按课程指南保持打开。
