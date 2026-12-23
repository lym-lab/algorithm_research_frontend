# N025 · SS-TD 音频水印与 RMS 增益补偿

[研究摘要 PDF](algorithms/group_n025_sstd/docs/summary.pdf) · [批量实验与复核说明](#9-研究代码与实验结果)

## 1. 小组与项目

小组编号为 **N025**。方法 ID 为 `group_n025_sstd`，提交分支为 [jiarong1226/algorithm_research_frontend · sstd-submission](https://github.com/jiarong1226/algorithm_research_frontend/tree/sstd-submission)。

| 成员 | GitHub | 主要工作 |
| --- | --- | --- |
| 葛嘉荣 | [jiarong1226](https://github.com/jiarong1226) | 测试鲁棒性，设计并验证 RMS 增益补偿，完成实验可视化与华为云部署 |
| 马玥 | [Ma-yue666](https://github.com/Ma-yue666) | 复现水印嵌入与提取、秘密共享，分析容量与安全性，完成相关交互页面 |

两人共同撰写报告。实验关注一个问题：带水印音频的音量整体改变后，能否利用保存的参考均方根值（RMS）恢复图像水印？平台在同一次运行中给出无攻击、调节音量后直接提取、补偿后提取三组结果。

## 2. 论文与代码来源

- Abbasi、Miao、Islam（2025），[A Secure and Robust Audio Watermarking Scheme Using Secret Sharing in the Transform-Domain](https://doi.org/10.1007/s00034-024-02881-1)。本组依据论文独立实现算法，未直接使用外部水印代码作为基线。
- 课程前端基于 [lym-lab 的 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)。[本组算法源码](algorithms/group_n025_sstd/src)与[方法配置](public/methods/group_n025_sstd.json)对应版本 1.0.0。
- 前端沿用课程仓库原有声明。[Python 依赖](algorithms/group_n025_sstd/requirements.txt)与[前端依赖](package.json)按各项目许可证使用。公开样例由[生成脚本](algorithms/group_n025_sstd/example.py)合成，不包含 SQAM 录音。

## 3. 本组实现内容

| 功能 | 完成情况与验证入口 |
| --- | --- |
| SS-TD 复现 | 已实现图像置乱、[秘密共享](algorithms/group_n025_sstd/src/secret_sharing.py)、变换域[嵌入](algorithms/group_n025_sstd/src/embedding.py)与[提取](algorithms/group_n025_sstd/src/extraction.py)。写入 PCM16 后重新读取，验证无攻击恢复。 |
| RMS 增益补偿 | 已实现[增益估计与补偿](algorithms/group_n025_sstd/src/gain_compensation.py)。以接收音频 RMS 除以攻击前带水印音频 RMS 估计增益，再将接收信号除以估计增益，在浮点域提取。 |
| 课程平台接入 | 已在[方法索引](public/methods/index.json)注册，通过[本地接口](algorithms/group_n025_sstd/api.py)一次完成三组对照。辅助参数仅在本次计算中传递，课程界面未提供单独上传 NPZ 提取的入口。 |

## 4. 输入、输出与参数

| 字段 | 类型 | 条件与用途 |
| --- | --- | --- |
| audio | 必填，1 个 WAV | 载体，单声道，44100 Hz，1–15 秒，最大 3 MiB，非静音，采样值在 [−1, 1] 内 |
| watermark | 必填，1 个 PNG | 水印，64 × 64 像素，最大 1 MiB，按灰度处理 |
| alpha | 数值，默认 0.25 | 嵌入强度，0.01–1.00，步长 0.01 |
| gain | 数值，默认 0.80 | 幅度倍率，0.25–1.50，步长 0.01，取 1 时作为对照 |

固定随机种子 42，门限 (2, 4)，取前两份恢复。两份 WAV 分别为带水印音频和增益调整后的音频，三张 PNG 为各阶段恢复的水印，JSON 汇总指标。文件链接见第 7 节。

## 5. 环境与安装

本地验证环境为 Windows、Python 3.12.16、Node.js 26.14，使用 CPU，无需 GPU、CUDA 或模型权重。主要依赖包括 NumPy 2.2.6、SciPy 1.15.3、PyWavelets 1.8.0 和 Starlette 1.11.1。以下两个 PowerShell 窗口均从仓库根目录开始。

**窗口一** 安装算法依赖并启动服务。

```powershell
cd algorithms/group_n025_sstd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8765
```

## 6. 启动与运行

**窗口二** 启动课程前端。

```powershell
npm.cmd install --no-package-lock
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

1. 打开 http://127.0.0.1:5173 ，在「内容水印」中选择「SS-TD 音频水印与 RMS 增益补偿」。
2. 从 [样例目录](public/samples/group_n025_sstd) 选择 input.wav 与 watermark.png，保留默认参数，运行后在结果区下载文件。
3. 前端按[配置文件](public/methods/group_n025_sstd.json)中的 adapter.endpoint 向 `http://127.0.0.1:8765/process` 发起 POST。修改服务端口时需同步修改该字段。
4. 在两个窗口分别按 Ctrl+C 停止服务。算法服务停止时清空内存结果，浏览器已下载的文件由使用者自行删除。

如需离线重建样例，在窗口一停止服务后运行 `.\.venv\Scripts\python.exe example.py`，将覆盖仓库中的同名样例文件。

## 7. 样例与实际结果

输入为 [3 秒合成音频](public/samples/group_n025_sstd/input.wav) 和 [灰度测试图](public/samples/group_n025_sstd/watermark.png)。取 alpha = 0.25，gain = 0.80。[带水印音频](public/samples/group_n025_sstd/marked.wav)相对原音频的信噪比为 24.60 dB。[调整后的音频](public/samples/group_n025_sstd/scaled.wav)未出现削波，估计增益为 0.79999953。

| 提取条件与输出 | 误码率 BER | 归一化相关性 NC | 像素准确率 |
| --- | ---: | ---: | ---: |
| [无攻击](public/samples/group_n025_sstd/baseline.png) | 0 | 1 | 100% |
| [0.8 倍增益，直接提取](public/samples/group_n025_sstd/direct.png) | 0.375854 | 0.899591 | 10.06% |
| [RMS 补偿后](public/samples/group_n025_sstd/corrected.png) | 0 | 1 | 100% |

[完整指标](public/samples/group_n025_sstd/metrics.json)显示，直接提取时图像仍保留部分结构，但仅约一成像素与原图完全一致。补偿后本例的全部像素恢复正确。该结果仅对应这组输入和参数。

## 8. 验证与已知限制

在仓库根目录运行以下命令，最后一项需要保持算法服务开启。

```powershell
npm.cmd test
npm.cmd run build
node algorithms/group_n025_sstd/verify.mjs
```

- 前端 6 项测试通过，构建成功。[接口联调脚本](algorithms/group_n025_sstd/verify.mjs)使用课程前端的请求函数，已验证样例上传、六个文件下载、增益为 1 的对照、损坏 WAV、参数越界和缺失水印。Edge 自动化测试覆盖 1366 和 390 像素两种窗口宽度，验证了页面刷新、素材移除与重选、缺少输入及越界提示、音频播放和六个结果文件下载。
- 本接口仅供本地运行，浏览器来源限 localhost 或 127.0.0.1 的 5173、4173 端口。华为云上的独立 Streamlit 演示与此接口分别运行。
- 单进程一次处理一项任务，忙时返回 429。取消等待后计算可能继续。结果在内存中最多保留 8 组，有效期 15 分钟。未测定峰值内存与稳定耗时。
- 补偿依赖可信参考 RMS，仅针对整体正比例增益。削波、压缩或局部增益变化可能造成不可逆失真。固定种子和示例密钥仅供课程复现。

## 9. 研究代码与实验结果

**[实验摘要 PDF](algorithms/group_n025_sstd/docs/summary.pdf)** · [历史数据核查记录](algorithms/group_n025_sstd/docs/R12-H3_实验数据与结论核查.md) · [20 个批量实验脚本](algorithms/group_n025_sstd/experiments) · [105 份 CSV](algorithms/group_n025_sstd/results)

以下结果来自原项目的批量实验。第 7 节的合成示例单独计算。精确恢复要求所有像素与参考水印一致。

| 研究问题 | 实验结果 | 对应记录 |
| --- | --- | --- |
| 音质与嵌入强度 | 20 段音频、9 张图像，α 为 0.25 和 1 时各恢复 180/180，平均 SNR 分别为 28.29 和 16.51 dB | [多水印对照](algorithms/group_n025_sstd/results/sqam_watermark_experiment/alpha_comparison.csv) · [强度曲线](algorithms/group_n025_sstd/results/sqam_alpha_experiment/alpha_metrics.png) |
| 无攻击与综合攻击 | 无攻击 40/40。27 种攻击条件下，α 为 0.25 和 1 时分别恢复 34/540 和 55/540 | [明细](algorithms/group_n025_sstd/results/sqam_full_robustness/robustness_results.csv) · [分类误码率](algorithms/group_n025_sstd/results/sqam_full_robustness/attack_family_ber.png) |
| RMS 补偿 | 排除单位增益后，直接提取 0/400，补偿后 399/400（99.75%）。未精确恢复的 1 组为 α = 0.25、PCM16 | [配对数据](algorithms/group_n025_sstd/results/sqam_gain_compensation/gain_results.csv) · [恢复率](algorithms/group_n025_sstd/results/sqam_gain_compensation/gain_exact_recovery_comparison.png) · [BER](algorithms/group_n025_sstd/results/sqam_gain_compensation/gain_ber_comparison.png) · [增益估计](algorithms/group_n025_sstd/results/sqam_gain_compensation/gain_estimation.png) |
| 容量与门限 | 1566 组计划配置中，1206 组完成且精确恢复。另 360 组容量不足，未计入恢复率 | [配置明细](algorithms/group_n025_sstd/results/sqam_size_threshold_experiment/size_threshold_results.csv) |
| 秘密共享 | 9 张图像 × 3 种尺寸 × 2 种门限，54 组全部重构成功。统计结果不足以证明密码学安全性 | [重构结果](algorithms/group_n025_sstd/results/paper_security_experiment/recovery_results.csv) |
| 论文对比 | 部分 SNR 和鲁棒性结果与原文有差异，未评测 ODG | [音质](algorithms/group_n025_sstd/results/paper_quality_experiment/quality_summary.csv) · [鲁棒性](algorithms/group_n025_sstd/results/paper_robustness_experiment/paper_comparison.csv) |

### 无需原始素材即可核查

在仓库根目录运行 `python algorithms/group_n025_sstd/verify_results.py`。[复核脚本](algorithms/group_n025_sstd/verify_results.py)仅使用标准库，从明细重新统计增益配对、无攻击、综合攻击、容量和秘密共享结果。原始记录与汇总表有重叠，带 pilot 的目录属于预实验。

### 运行独立 Streamlit 页面

沿用第 5 节的虚拟环境，在仓库根目录打开 PowerShell，安装[研究依赖](algorithms/group_n025_sstd/research-requirements.txt)并运行[测试](algorithms/group_n025_sstd/tests)和[应用](algorithms/group_n025_sstd/app.py)。

```powershell
cd algorithms/group_n025_sstd
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r research-requirements.txt
& $py -m pytest tests -q
& $py -m streamlit run app.py --server.address 127.0.0.1
```

在水印嵌入页选择「上传WAV」和「上传图片」，使用第 7 节的两个文件，尺寸选 64。独立提取时上传同一次嵌入下载的 WAV 和 NPZ。实验分析页直接读取随附 CSV。已在本机通过 24 项测试、313 项子测试和 Streamlit 六页加载检查，未逐项测试所有交互。

### 重跑实验与数据来源

批量脚本会写入 results/。请在独立工作副本中执行，以便保留原始对照。以下示例在上述目录中运行，使用合成音频和 scikit-image 自带的 camera 图像。

```powershell
& $py prepare_audio.py
& $py prepare_data.py
& $py experiments/run_alpha_experiment.py
```

- SQAM 实验需自行取得有权使用的 EBU SQAM 录音，按[录音清单](algorithms/group_n025_sstd/results/sqam_dataset/dataset_manifest.csv)的 Audio 列命名，放入 `data/audio/sqam_raw/`。运行 `& $py prepare_sqam.py` 预处理，再运行 `& $py experiments/run_sqam_gain_compensation.py`。该实验使用 cameraman_64.png，包含 0.25、0.5、0.8、1、1.2、1.5 六种增益，1 为对照。
- 多图研究还需按[图像与尺寸清单](algorithms/group_n025_sstd/results/paper_security_experiment/recovery_results.csv)自行准备获授权的灰度 PNG，放在 `data/watermarks/`，命名如 `boat_64.png`。prepare_data.py 仅生成 cameraman 的三个尺寸。不同素材版本可能改变结果。
- 仓库未附原始 SQAM、第三方标准图库、逐次输出音频或配对参数。此次核查使用归档记录，未重新执行全部历史实验。

## 10. 课程文档

[算法提交指南](docs/算法提交指南.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查清单](docs/接入自查清单.md) · [平台使用说明](docs/使用说明.md)
