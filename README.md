# 第42组 · 双声道 LCBC 音频水印论文复现

[公网演示](https://159.138.20.89/#/methods/group_42_audio_watermark) · [方法 JSON](public/methods/group_42_audio_watermark.json) · [算法说明](backend/watermark/README.md) · [云端部署](backend/deploy/README.md) · [实验成果](results_group_42/)

| 成员 | v0.2 主责 | 实际贡献 |
| --- | --- | --- |
| A · Jiajia796 | 论文核心算法、水印嵌入与提取 | 核心引擎、受控重分帧、演示素材与平滑验证、成果整合，参与后期联调与部署实施 |
| B · u_Y（提交署名） | 攻击实验、指标统计、可视化、系统平台与云端部署 | 音频 I/O、攻击与评价工具、FastAPI 和前端接入、批量实验与波形展示、初版部署模板，参与后期联调 |

后期联调与云端部署由双方协作完成。B 提供初版部署模板，A 参与 ECS 上线、HTTPS 配置与最终交付。

## 论文与实现

复现 Tianrui Zong 等发表于 *World Wide Web* 25 (2022), 357–379 的 [Desynchronization-attack-resilient audio watermarking mechanism for stereo signals using the linear correlation between channels](https://doi.org/10.1007/s11280-021-00897-0)。采用论文 DCT/IDCT、声道间 Pearson 相关、Algorithm 1/2、PN 异或加扰和双同步码，支持从 PCM16 WAV 回读独立提取。原音波形仅用于嵌入及可选平滑，受控提取使用已知原始每声道采样点数或整体长度比例。

- [backend/watermark](backend/watermark/) 包含核心算法与配置。
- [backend/service](backend/service/) 包含 WAV 处理、HTTP 接口和实验工具。
- [src](src/)、[public/methods](public/methods/) 和 [public/samples](public/samples/group_42_audio_watermark/) 提供网页、方法注册和原创试听样例。
- [results_group_42](results_group_42/) 包含原实验数据、修订汇总与正式图表。
- [backend/deploy](backend/deploy/) 包含部署模板和复现步骤。

## 网页与 API

输入为 44.1 kHz、双声道 PCM16 WAV，单文件上限 30 MiB。样例是本组用 Python 程序合成的 16 秒电子音乐。点击“用样例试一试”，选择嵌入并输入 `A1B2C3D4`，可播放、查看波形和下载。重新上传下载的 WAV，切换提取并保持 10 bps、PN seed 42、T1=0.8，即可独立恢复 ID。也可选 20 bps。开启受控重分帧时，原始每声道采样点数和长度比例二选一。

老师平台可导入[方法配置](https://159.138.20.89/methods/group_42_audio_watermark.json)。`POST https://159.138.20.89/process` 接收 multipart 字段 `input_audio`、`method_id=group_42_audio_watermark` 和 JSON 字符串 `parameters`。响应包含 `message` 与 `artifacts`，嵌入返回 WAV、波形 PNG 和 JSON，提取返回 JSON。示例参数：

```json
{"operation":"embed","payload_hex":"A1B2C3D4","embed_rate_bps":10,"pn_seed":42,"t1":0.8,"boundary_smoothing":true}
```

独立提取使用 `{"operation":"extract","embed_rate_bps":10,"pn_seed":42,"t1":0.8}`。公网 HTTP 入口跳转 HTTPS，接口和文件使用同一个 HTTPS 地址。

## 本地运行

使用 Python 3.10+ 和 Node.js 22，安装依赖后从仓库根目录启动：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.service.api:app --host 127.0.0.1 --port 8000
```

在另一个终端执行 `npm ci`、`npm run dev`，打开 Vite 输出的本机地址。仓库内正式方法默认使用云端 API。若要完全本地验证，在本地开发副本把方法 JSON 的 endpoint 改成 `http://127.0.0.1:8000/process`，两份样例来源改回 `samples/group_42_audio_watermark/input.wav` 和 `samples/group_42_audio_watermark/marked.wav`。

## 实验与限制

- 16 秒正式样例的 PCM16 回读中，10 bps 恢复 2/2 块，20 bps 恢复 5/5 块，版权 ID 均为 `A1B2C3D4`。
- 约 1 ms 边界平滑是独立、可关闭的嵌入后处理。样例的边界跳变 P95 从约 0.145 降至 0.033，128 个嵌入帧的判决一致。网页默认开启。
- G5 的 156 条记录使用 6 段音频、10 bps、关闭平滑。90%/110% Fourier 重采样时，平均同步率从固定分帧 0% 提高到受控分帧 91.7%/100%。独立时间缩放和音调缩放在该批次均未恢复同步，BER 为 N/A。
- 目前提取依赖已知分帧方式，未实现未知采样起点自动搜索。Coverage 按块序号统计，无法独立确认攻击后重复块的原始身份。SNR 是波形指标。ODG 和论文全部对照实验未复现。

[同步率与 BER](results_group_42/attack_sync_ber.png) · [PCM16 波形对比](results_group_42/waveform_compare.png) · [边界平滑](results_group_42/boundary_comparison_g3.png) · [修订汇总表](results_group_42/summary_table_g4.csv)
