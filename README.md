# 第N047组 · 基于校准侧信息的 MP3 音频水印篡改检测与定位复现

[作者程序交叉验证与表 4 实验](algorithms/n047_mp3/docs/author_validation.md)已在真实音频上完成。Octave 与 Python 写入相同位址得到相同字节，作者特征原样读回 585/585。正常转码后无法完整读回。附独立一位校验实验、音质测量和增强版幅值对照。

本项目接入 [lym-lab 课程统一前端](https://github.com/lym-lab/algorithm_research_frontend)。在「方法集合」打开 N047，可上传 MPEG-1 Layer III 音频、嵌入并试听水印、下载处理结果、验证登记音频、查看检测结论与疑似区间。

| 项目 | 信息 |
| --- | --- |
| 组号 | N047 |
| 选题 | 基于校准侧信息的 MP3 音频水印篡改检测与定位 |
| 组员及分工 | 零兆媛（[Anyakwi](https://github.com/Anyakwi)）独立完成论文核查、算法复现、实验、前后端、华为云部署及汇报材料。 |
| 方法 ID | `n047_mp3` |
| 本组 Fork | [Anyakwi/algorithm_research_frontend](https://github.com/Anyakwi/algorithm_research_frontend) |
| 提交分支 | `n047-integration` |

## 方法与来源

选题论文为 Masmoudi 等人的 *MP3 Audio watermarking using calibrated side information features for tamper detection and localization*（2024）。项目使用作者仓库 commit `2a9cbea112dc0a1915bd1831d9b35612bcfdf4f5` 的 MPEG Huffman 码表，补写 Python 帧解析、符号位写入、侧信息标签、ID3 登记验证和定位。另有论文校准实验和同步增强版。本地 [图 18 实验](algorithms/n047_mp3/docs/figure18.md) 已实现重建，原位水印同步仍未成功。常规实验使用多位选位，另有严格每帧一位的容量核查。 [论文](https://doi.org/10.1007/s11042-024-18202-2) · [作者仓库](https://github.com/SalmaMasmoudi/MP3tamperdetection)

算法代码在 [algorithms/n047_mp3](algorithms/n047_mp3)，方法配置在 [n047_mp3.json](public/methods/n047_mp3.json)。上游作者仓库未见整体再分发许可证，因此运行时独立取得固定版本；引用版权遵照上游各文件说明。LibriSpeech 演示素材遵照 CC BY 4.0。 [数据来源](https://www.openslr.org/12)

## 输入与输出

- 输入字段 `audio` 接收一份不超过 12 MiB、至多 15 分钟的 MPEG-1 Layer III MP3。
- 参数 `operation` 可选 `protect` 和 `detect`，分别执行登记嵌入或验证。短音频另可选 `paper_protect` 或 `sync_protect`，下载后重新上传，使用 `experiment_detect` 和自动填入的 `experiment_id` 回验。推荐 20 秒内的片段。增强版假定同配置 128 kbps LAME 转码。
- 保护输出可试听的 MP3 和帧统计 JSON。检测输出 JSON，包含状态、水印 BER 和可获取的疑似帧区间。
- 接口返回的结果链接有效期约 10 分钟，空间不足时较早的结果可提前清理。浏览器取消等待后，后端可能继续完成当前处理。

## 本地运行

准备 Node.js 22 或更新的 LTS 版本、Git、Python 3.12 或 3.14。独立算法服务使用 CPU，无训练、权重或 GPU 依赖。从 Fork 根目录运行以下 PowerShell 命令：

```powershell
npm install
npm run build
$env:N047_COURSE_DIST = (Resolve-Path dist).Path
Set-Location algorithms/n047_mp3
git clone https://github.com/SalmaMasmoudi/MP3tamperdetection.git upstream/MP3tamperdetection
git -C upstream/MP3tamperdetection checkout --detach 2a9cbea112dc0a1915bd1831d9b35612bcfdf4f5
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
$env:N047_KEY = (.venv/Scripts/python.exe -c "import secrets; print(secrets.token_hex(32))")
.venv/Scripts/python.exe -m uvicorn n047.web:app --host 127.0.0.1 --port 8000 --limit-concurrency 24
```

打开 [N047 方法页](http://127.0.0.1:8000/#/methods/n047_mp3)，选择「用样例试一试」后运行。用该服务生成的文件再执行检测，预期状态为完整。重启后如需验证旧文件，务必复用此前安全保存的项目密钥。统一前端和接口由同一服务提供，通过运行时方法清单确定接口地址。

**推荐验收流程**　选择第三个样例，点击「用样例试一试」，运行「同步增强」。试听并下载生成的 MP3，保留自动填入的实验编号，重新上传下载的文件，选择「实验回验」。原样回验预期为完整。对照论文路径时改选「论文实验」，重新保护并用新编号回验。

**服务访问**　后端提供 `GET /healthz` 和 `POST /api/course/n047`。华为云 Ubuntu 24.04 ECS 已部署并经 SSH 隧道验证，服务仅监听回环地址。助教可按上方步骤独立本地运行，无需云主机账号。已授权的演示者可参考 [SSH 接入说明](algorithms/n047_mp3/docs/cloud_ssh.md)。

## 样例与实际结果

| 样例 | 输入 | 输出与结果 |
| --- | --- | --- |
| LibriSpeech 1272-128104-0000 | [输入 MP3](public/samples/n047_mp3/input.mp3) | [保护 MP3](public/samples/n047_mp3/protected.mp3)，226 帧，BER 为 0 |
| 局部替换 32 帧 | [待检测 MP3](public/samples/n047_mp3/local_edit.mp3) | [检测记录](public/samples/n047_mp3/verified_run.json)，疑似区间 1.959–2.795 秒。[定位图](public/samples/n047_mp3/localization.png) |

上述音频来自 LibriSpeech dev-clean，已编码为 MP3，并对相应样例嵌入或局部替换。检测展示样例使用本组 ECS 的登记密钥。换用另一服务实例时，请先重新保护一份输入，再验证该实例生成的输出。4 段音频批量执行 28 次检测，已登记文件级对照 16/16。普通转码可能改变流或丢弃登记，无法仅凭此结果归因于恶意篡改。 [实验记录](algorithms/n047_mp3/docs/experiment.md)

## 验证与文档

在 Fork 根目录运行 `npm test` 和 `npm run build`。后端测试在已按上文准备环境的 `algorithms/n047_mp3` 目录下运行。重做批量实验时请安装带 libmp3lame 的 FFmpeg 和 FFprobe。

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

本次前端测试通过 6 项，生产构建成功，后端测试通过 19 项。论文实验原样回验通过，正常转码仍可能造成水印失步。独立增强版在表 4 时间窗的替代音频上使用默认幅值时检出 24/28 次编辑，另 4 次无法验证。CLI 选用幅值偏好 4 时检出 27/28 次，另 1 次无法验证，两种设置各 14 次阴性对照均通过。幅值偏好 4 会降低信噪比，网页保留默认值 2。详见[实验设计与拒判分析](algorithms/n047_mp3/docs/author_validation.md)。

- 前端契约测试与生产构建通过。ECS 上使用 Edge 实测上传、保护、下载、回验和定位。 [浏览器实测记录](algorithms/n047_mp3/results/course_validation.json) · [工作台截图](algorithms/n047_mp3/results/course_workbench.png)
- [增强版实测及复现](algorithms/n047_mp3/docs/paper_sync_experiment.md) · [ECS 三条路径实测](algorithms/n047_mp3/results/ecs_sync_validation.json)
- [方法与实现依据](algorithms/n047_mp3/docs/method.md)
- [论文全文核对与本地 CLI 实验](algorithms/n047_mp3/docs/paper_fulltext_review.md)
- [源码与 Octave 核查](algorithms/n047_mp3/docs/reproduction_audit.md)
- [实验结果 CSV](algorithms/n047_mp3/results/cases.csv)
- [平台原使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md)
