# N038 音频水印主模型与平台接口

[方法配置](../../public/methods/n038_audio.json) · [音频样例](../../public/samples/n038_audio) · [验证汇总](results/summary.csv) · [逐种子记录](results/by_seed.csv)

本模块与仓库中的 N038-V4-V5 共用 SC-SGELU-DCNN 网络、信号处理前端、GFEVO 搜索和 V4/V5 编解码器。论文为 A. Patil、R. Shelke、D. Hiran（2026）的 [A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security](https://doi.org/10.1007/s11042-026-21865-8)。本组按论文自行实现，保留项目对未披露细节的具体处理。平台基于 [lym-lab 的算法研究前端](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，第三方依赖遵循各自许可。

## 模型与验证

| 方案 | 工作内容 | 完整恢复 | 错误位 | 平均 PSNR |
| --- | --- | ---: | ---: | ---: |
| csvd_select | 改进主模型，GFEVO 初选后按奇异值筛选 32 帧 | 3,440 / 3,440 | 0 | 54.586 dB |
| raw_coefficient_matrix | 关闭奇异值选帧的配对消融 | 3,438 / 3,440 | 2 | 51.962 dB |
| main | 原 A48 基线，保留全秩分解与重建 | 3,438 / 3,440 | 2 | 51.962 dB |
| energy_guided | 通过能量信息引导初始化与搜索 | 3,436 / 3,440 | 4 | 52.428 dB |

以上为第 20 轮已有无扰动验证记录。每组使用同一划分的 344 段音频和 10 个种子，共 3,522,560 位。PSNR 先在每个种子内按样点数合并 MSE，再按种子平均。主模型相对关闭组选帧的平均 PSNR 提高约 2.624 dB。两组分别训练，该结果无法单独证明矩阵转换的作用。

[训练入口](e20/train20.py) · [CSVD 选帧](e20/csvd20.py) · [能量引导选位](e20/guided.py) · [消融调度](e20/queue20.py) · [收发接口](e20/interface20.py) · [HTTP 服务](e20/service.py)

V4 和 V5 复用 main 的接收网络，分别采用 56 时隙与 96 时隙。V5 将候选频点集中到 375 至 3,812.5 Hz。两者为独立的鲁棒性扩展，在低通与变速下表现各有差异。早期多组消融入口仅覆盖部分实验，未附全部 14 组历史训练档案。实验载荷只用于功能验证。

## 本地运行

在整个前端仓库根目录执行命令。Python 3.12、CPU、Node.js 22 或更新 LTS。项目依赖见 [requirements.txt](requirements.txt)。本模块从同一仓库内的 N038-V4-V5/e20 加载共享源码，也兼容两层同名目录，勿单独移出仓库。

1. 向组内模型持有人取得原始 N038_E20_B_v2.zip，放在仓库外。下面假设它放在仓库的上一级。如在其他位置请替换路径。模型由本地服务管理，安装脚本逐份验证 SHA-256，将 40 份权重存入用户主目录下的 .n038/e20。不要提交权重或训练数据。
2. 启动后端。以下检查包括 8 个主模型及对照样例、单批训练更新和接口测试。MP3 需要本地 FFmpeg 支持 libmp3lame。

```bash
python -m pip install -r algorithms/n038_audio/requirements.txt
python algorithms/n038_audio/e20/install_weights.py ../N038_E20_B_v2.zip
python -B algorithms/n038_audio/e20/check.py
python -B algorithms/n038_audio/e20/test_service.py
python -B algorithms/n038_audio/e20/service.py
```

3. 保持该窗口运行，另开终端在仓库根目录执行以下命令。

```bash
npm install
npm test
npm run build
npm run dev
```

4. 在浏览器打开终端输出的本地地址，选择“音频水印 · CSVD 选帧与 V4、V5 对照”，加载主模型样例，选择种子 121 和无扰动，开始处理。可下载带水印 WAV、公开参数和报告。启用扰动时额外输出接收音频。

## 参数、样例与限制

本地服务以 multipart/form-data 接收 POST http://127.0.0.1:8038/process，请求的 method_id 为 n038_audio。输入 input_file 为单个 16 kHz 单声道 PCM16 WAV，大小不超过 1 MiB，时长至少 4 秒且小于 8 秒。parameters 为 JSON 字符串。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| profile | csvd_select | 选上表任一方案或 v4、v5 |
| seed | 121 | 121 至 130 的整数，控制测试图像及网络权重 |
| condition | clean | clean 无扰动、speed105 变速、lowpass4k 低通、mp3_64k 压缩 |

固定[输入 WAV](../../public/samples/n038_audio/input.wav)，种子 121。以下为接口实际处理该段合成音频的结果。

| 方案及条件 | 输出音频 | 恢复报告 |
| --- | --- | --- |
| 主模型，无扰动 | [带水印音频](../../public/samples/n038_audio/csvd_select.wav) | [0 位错误](../../public/samples/n038_audio/csvd_select.json) |
| V4，1.05 倍变速 | [接收音频](../../public/samples/n038_audio/v4.wav) | [0 位错误](../../public/samples/n038_audio/v4.json) |
| V5，4 kHz 低通 | [接收音频](../../public/samples/n038_audio/v5.wav) | [0 位错误](../../public/samples/n038_audio/v5.json) |

本地接口一次处理一段，结果仅放在内存，最多 32 次，15 分钟后不可访问，重启即清空。取消等待后计算可能继续。服务只面向本机 HTTP 前端，未部署公网服务。已测试 Python 收发与表单接口、跨域结果下载和异常参数。前端构建、浏览器预览及小组仓库联调需另行验证。样例只验证这段音频，其他音频可能出现误码。

## 重新训练

在 algorithms/n038_audio/data 下另备 N038_audio20.zip 和 metadata 目录中的 partitions_v1.json、prepared_audio_manifest.json。仅训练时需要 29 条训练短片和 6 条验证录音。保留原始顺序，训练使用第 60 至 64 秒，短片验证使用第 130 至 134 秒，全时长验证应为 344 段。先训练关闭组，主模型复用该组的初始位置。

```bash
cd algorithms/n038_audio
python e20/train20.py --audio data/N038_audio20.zip --groups raw_coefficient_matrix main energy_guided --seeds 121 --jobs 1
python e20/csvd20.py --audio data/N038_audio20.zip --seeds 121 --jobs 1
```

省略种子参数可以执行 121 至 130 全部种子。新训练文件写入 runs 目录，接口仍使用安装到本机的第 20 轮冻结模型。
