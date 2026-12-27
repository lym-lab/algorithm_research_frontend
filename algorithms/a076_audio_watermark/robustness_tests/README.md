# A076 鲁棒性拓展实验

这是基于原A076部分复现项目增加的离线实验模块，用于汇报补充工作量、失败案例和思考。没有达到通用抗压缩的预期目标，不表述为完整复现论文或已解决压缩问题。

本目录不修改或替换上一级的算法、server.py、部署配置和前端。原服务保持原行为，容差候选只在明确选择的实验配置中使用。

## 文件分类

| 位置 | 用途 |
|---|---|
| scripts/ | 嵌入调用、批处理、媒体检查、诊断、汇总和报告生成 |
| tests/ | 轻量框架测试 |
| algorithm_source/ | 独立算法快照、只增加可观测信息的副本与显式容差候选 |
| config.*.portable.json | 按真实音频、候选、阴性对照、微信案例命名的配置 |
| results_summary/ | 12月20日已测实验的精简CSV和核对结果 |
| docs/ | 实验范围、失败案例和代码来源说明 |

私有音频、视频、密钥、输入归档、本机配置、运行日志和中间文件不随代码上传，运行时生成在本目录并由本目录.gitignore排除。历史CSV中的evidence路径指向本地原始记录包，不代表仓库附带了全部媒体证据。

## 安装和快速验证

在本目录操作。本次测试使用Python3.12和NumPy2.3.5。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-tools.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_harness.py -v
.\.venv\Scripts\python.exe scripts/run_smoke.py
```

快速验证只读取仓库已有的public/samples/a076_audio_watermark示例，实际执行嵌入、密钥保存、T04基线提取和MP3处理提取，不依赖私有数据。默认自动查找工具，也支持--ffmpeg和--ffprobe完整路径。未处理基线必须恢复且BER为0；压缩后的提取失败是有效实验结果，不等于程序运行失败，失败时BER留空。

## 完整实验

### 真实音频素材下载

完整复现拓展鲁棒性实验需要额外的真实音频素材 `real_audio.zip`，其中包含 5 段真实音频。

- 百度网盘下载链接：<https://pan.baidu.com/s/1PV8xhUJMvkxU6EVYLatrNQ?pwd=fg6j>
- 提取码：`fg6j`

下载后，请将 `real_audio.zip`（无需解压）放入本地 `robustness_tests/inputs/` 目录（没有该文件夹请新建）。该素材仅用于拓展实验，不需要上传到 GitHub，主项目的安装和运行也不依赖该素材。

### 运行步骤

在本目录安装图表依赖后执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe scripts/run_all.py --archive inputs/real_audio.zip --jobs 2
```

归档应包含 prepare_user_samples.py 列出的五份音频条目。此数据不随代码仓库上传，请通过上方网盘链接下载。完整计算耗时较长；若只核验代码是否能跑，先运行快速验证。批处理保留实际失败状态，不以假定 BER 填表，也不把重复裁剪当成独立录音样本。

原方法使用 adapter_local.py；容差 0.3 候选使用 adapter_tolerance.py。候选结果保存在独立目录，不覆盖原方法 330 组数据。尚未做独立留出音频验证，也没有将候选部署到云端。

微信案例属于一份仓库合成示例，独立于五份真实音频。若需复跑微信案例，需在 platform_tests/wechat_public_demo_20261220 放入配套资料（发送前后视频及 WAV、original.wav、crop_key.txt、marked_reference.wav、expected_watermark.txt、receipt_manifest.json 及交接说明）；这些文件由本地完整实验材料提供，不随代码发布。运行 scripts/run_wechat_case.py。只有原始数据齐备时才生成该案例结论；没有实际微信输入不模拟成平台结果。

## 结果解释

原方法30组基线均恢复，额外处理的300组未完整恢复。容差探索在同五份输入的MP3 320kbps六种裁剪对照中，恢复数由0/30变为24/30，恢复者BER为0；人声音乐仍失败，低码率能力未解决。结果范围与限制见docs/EXPERIMENT_SUMMARY.md。

这些是对本组简化实现的测试，不是原论文完整方法的性能结论。能量SNR不等同于感知音质评价。完整恢复BER、筛选后部分BER和筛选前候选误差必须区分。
