# 赵佳鑫3493_李思衡2609：A Robust Watermarking Method for Speech Legitimacy Authentication Based on SSVR and TFJF

> 本文件是**本组成果说明**，不是平台模板的副本。算法研究平台（baseline）的原始介绍保留在 [平台说明](docs/platform_overview.md)，接入规范见 [算法接入规范](docs/算法接入规范.md)，本组的提交自查见 [接入自查清单](docs/接入自查清单.md)。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组别标识 | 赵佳鑫3493_李思衡2609 |
| 选题编号 | N024 |
| 选题名称 | A Robust Watermarking Method for Speech Legitimacy Authentication Based on SSVR and TFJF |
| 成员 | 赵佳鑫（学号后 4 位 3493）、李思衡（学号后 4 位 2609）；组内共享 GitHub 账号 `ye-0602` |
| 方法 ID | `ssvr_tfjf_speech_watermark` |
| 本组仓库与提交分支 | https://github.com/ye-0602/algorithm_research_frontend ，分支 `feature/group-ssvr-tfjf-speech-watermark` |
| 资源下载 | [百度网盘](https://pan.baidu.com/s/1ixZQHA7JBvh6Z7bJuGS1PQ) 提取码 `8888`（源码 zip 含 68 条 THCHS-30 音频 / Word 报告 / 汇报 PPT / 演示录屏） |

本组方法解决的是**语音合法性认证**：在语音中嵌入人耳不可感知、经得起内容保持操作（CPO）的比特信息，接收端**不需要原始音频**即可判断「这段语音是否由授权系统生成、内容是否未被篡改」。输入为 16 kHz 单声道语音，输出为嵌入水印后的语音与一份盲提取判决报告；目标效果是在保持较高信噪比与主观质量的同时，让载荷在常见攻击与失同步攻击下仍可恢复，并给出与载荷内容无关的盲判决结论。

分工：李思衡负责论文精读与算法复现（DTCWT / TFJF / SSVR / 式 (19)）、THCHS-30 全量实验与消融、可训练判决层训练、华为云部署、汇报 PPT、平台接入与冷启动验证，以及课程要求的成果提交与邮件交付；赵佳鑫负责早期简化实现与 Web 演示流程、Word 报告与演示手册、部署备选方案、一键演示与环境自检工具。

## 2. 论文与代码来源

- **论文名称、作者、年份与论文链接**：A Robust Watermarking Method for Speech Legitimacy Authentication Based on SSVR and TFJF，F. Xu, J. Li, X. Xu，*Circuits, Systems, and Signal Processing*, 45(2): 1374–1401, 2026。DOI：<https://doi.org/10.1007/s00034-025-03292-6>
- **使用的 baseline/开源项目及版本或提交链接**：算法研究平台 <https://github.com/lym-lab/algorithm_research_frontend>，本组分支基于 `main` 的提交 `bc0f399`。该论文**未开源**，平台提供的是接入规范与前端框架，算法主体由本组按论文公式自行实现。
- **本组算法代码位置或源码仓库及版本链接**：[algorithms/ssvr_tfjf_speech_watermark/](algorithms/ssvr_tfjf_speech_watermark/)（随本 PR 一并提交）；算法服务在线实例：`http://1.94.232.200/`
- **第三方许可证与引用说明**：
  - 平台前端代码版权归 `lym-lab` 所有，遵循其仓库许可；本 PR 仅新增本组方法配置、样例与 `algorithms/` 目录，未修改平台原有前端代码。
  - 实验音频取自 **THCHS-30** 语音数据集（Wang & Zhang, 2015，<http://www.openslr.org/18/>，Apache-2.0），公开可下载与展示；仓库内只保留 1 条样例音频用于方法展示，其余数据由 `scripts/prepare_data.py` 按需下载。
  - 判决层权重 `models/detector.pt` 由本组在本机 RTX 4060 上训练得到（train_acc 0.9814 / val_acc 0.9826），**按平台规范不随仓库提交**，由算法服务持有。

## 3. 本组实现内容

本组从论文公式出发实现了完整的语音合法性认证水印链路，并为其补齐了 Web 前端、云端部署与平台接入层。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 3 级双树复小波（DTCWT）分解与重构 | 已完成 | `algorithms/ssvr_tfjf_speech_watermark/src/wm/dtcwt.py`；与 PyWavelets 参考实现的逐点对照见 `docs/复现报告.md` |
| TFJF 时间频率跳变调制（论文式 19） | 已完成 | `src/wm/dtcwt.py` 与 `src/wm/features.py`；子带分组效果见 `results/figures/fig5_tfjf_groups.png` |
| SSVR 信号与语音方差比自适应嵌入深度 | 已完成 | `src/wm/features.py`；嵌入前后 SSVR 统计见 `results/ssvr_stats.csv` |
| 文本载荷编码、逐帧嵌入与盲提取 | 已完成 | `app/server.py` 的 `_text_to_bits` / `_bits_to_text`；在线实测载荷 `LEGIT-2026` 完全还原（BER 0.00%） |
| 与载荷内容无关的盲判决（SSVR 偏离占比） | 已完成 | `app/server.py`；干净语音约 0.204，含水印语音 1.000，攻击后 0.642~1.000，阈值 0.50 |
| 24 种 CPO / 失同步攻击实现 | 已完成 | `src/wm/attacks.py`；14 种常见攻击 + 10 种失同步攻击，另加 WECHAT 二次转码，共 25 行结果表 |
| 可训练判决层（PyTorch） | 已完成 | `scripts/train_detector.py`；本机 RTX 4060 训练，train_acc 0.9814 / val_acc 0.9826。**在线服务不依赖 torch** |
| SNR / PESQ / BER 指标 | 已完成 | `src/wm/metrics.py`；PESQ 需 C 扩展，Windows 无 MSVC 时不可用，见第 8 节 |
| Web 前端（5 个页签） | 已完成 | `app/static/index.html`；零外部依赖的原生 JS + Canvas，浏览器控制台 0 报错 0 警告 |
| 华为云 ECS 部署（systemd + nginx） | 已完成 | `algorithms/ssvr_tfjf_speech_watermark/deploy/`；在线实例 c7.2xlarge.2 / 8 vCPU / 16 GiB / Ubuntu 22.04.5 |
| 平台 HTTP 适配端点与 CORS | 已完成 | `app/platform_api.py`；`POST /api/platform/process` 已通过公网 multipart 实测，契约与 `docs/算法接入规范.md` 一致 |
| HTTPS 接口 | 未完成 | 当前仅提供 HTTP；原因与规避方式见第 8 节 |

## 4. 输入、输出与参数

### 输入素材

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，`audio/wav` / `audio/x-wav` / `audio/mpeg` / `audio/flac` | 是 | 单文件 ≤ 25 MB；服务端统一解码为 16 kHz 单声道浮点，非 16 kHz 会重采样；时长 ≤ 60 s（对应 3000 帧、载荷上限 150000 bit） |

### 参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `payload` | text | `"LEGIT-2026"`，≤ 64 字符 | 要嵌入的文本载荷，盲提取后应还原为同一文本 |
| `sampling_interval` | integer | 默认 8，范围 1–40 | 每隔多少帧嵌入一个比特；越小容量越高、鲁棒性越弱 |
| `embed_depth` | number | 默认 0.3，范围 0.05–1.0，步长 0.05 | 自适应关闭时使用的固定嵌入深度 d |
| `adaptive_depth` | boolean | 默认 true | 是否按 SSVR 自适应调整嵌入强度（论文默认做法） |
| `attack` | select | 默认 `none` | 嵌入后施加的内容保持攻击；可选 `none`/`RS`/`RQ`/`EA`/`LF4`/`N20`/`N30`/`AS1.1`/`MP364`/`J1/10`/`TS1.1`/`PS1.1`/`WECHAT` |
| `blind_detect` | boolean | 默认 true | 是否对返回音频做一次盲提取并给出判决结论 |

### 输出

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `watermarked.wav` | WAV | 嵌入水印（并按 `attack` 施加攻击）后的语音，可直接试听 |
| `report.json` | JSON | 盲提取判决、SSVR 偏离占比、BER、SNR / PESQ、帧数与载荷容量等完整指标 |

## 5. 环境与安装

- **已验证的操作系统、Python 和主要依赖版本**：Ubuntu 22.04.5 LTS + Python 3.10（云端）；Windows 11 + Python 3.14（本机）。主要依赖：`numpy`、`scipy`、`PyWavelets`、`soundfile`、`matplotlib`、`fastapi`、`uvicorn`、`python-multipart`、`lameenc`、`pystoi`，可选 `pesq`（需 C 扩展编译器）。
- **CPU/GPU 型号、CUDA 版本、内存/显存要求**：在线推理为纯 CPU，已在 **8 vCPU / 16 GiB**（华为云 c7.2xlarge.2，Intel Ice Lake）上验证，单次一键演示约 2 秒；不需要 GPU。判决层训练阶段需要 GPU（本组使用 RTX 4060，PyTorch 2.0.1 + CUDA 11.4）。
- **依赖文件位置**：`algorithms/ssvr_tfjf_speech_watermark/requirements.txt`（含 pesq）；Windows 无 MSVC 时改用同目录的 `requirements-min.txt`（不含 pesq）。
- **权重下载来源、版本和放置位置**：判决层权重 `models/detector.pt` 由算法服务持有，不随仓库提交；本地若需运行 `scripts/train_detector.py` 可自行训练，或直接使用在线服务。

安装命令（在 `algorithms/ssvr_tfjf_speech_watermark/` 下执行）：

```bash
# Ubuntu / Linux（有 gcc，pesq 也能装）
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Windows 无 MSVC：用最小依赖清单，否则 pesq 编译失败会中断整条安装
python -m venv .venv && .venv\Scripts\activate
pip install -i https://repo.huaweicloud.com/repository/pypi/simple/ \
    --trusted-host repo.huaweicloud.com -r requirements-min.txt
```

## 6. 启动与运行

### 6.1 启动算法服务（两种方式）

**方式 A：使用已部署的在线服务（推荐，无需自建环境）**

在线实例已部署本组完整代码与 THCHS-30 数据，公网可直接调用：

```bash
# 健康检查
curl http://1.94.232.200/api/health

# 平台适配端点（也是本方法在平台上的 adapter endpoint）
curl http://1.94.232.200/api/platform/manifest

# 自带一键演示（等价于平台里的实时调用）
curl "http://1.94.232.200/api/demo"
```

**方式 B：本地自建服务**

```bash
cd algorithms/ssvr_tfjf_speech_watermark
source .venv/bin/activate
python check_env.py          # 末行应为 [READY]
python start_demo.py         # 启动 http://127.0.0.1:8000/
# 另开一个终端
python verify_web.py         # 末行应为 [PASSED]
```

云端自建与重启（华为云 ECS，Ubuntu 22.04）：

```bash
cd algorithms/ssvr_tfjf_speech_watermark
bash deploy/bootstrap.sh      # 装依赖 → 建 venv → 注册 systemd → nginx 反代 80→8000
sudo systemctl restart wm-watermark
curl http://127.0.0.1:8000/api/health
```

### 6.2 在前端安装依赖、启动并找到本组方法

```bash
git clone https://github.com/ye-0602/algorithm_research_frontend.git
cd algorithm_research_frontend
npm install
npm run dev
```

浏览器打开终端打印的地址，在「方法集合」中搜索 `SSVR`，即可看到本组方法 **SSVR + TFJF 语音合法性认证水印**（方法 ID `ssvr_tfjf_speech_watermark`）。

### 6.3 第一次运行

1. 在方法详情页上传 `public/samples/ssvr_tfjf_speech_watermark/input_thchs30_a19_233.wav`；
2. 参数保持默认（`payload=LEGIT-2026`、`sampling_interval=8`、`embed_depth=0.3`、`adaptive_depth=true`、`attack=none`、`blind_detect=true`）；
3. 点击「开始处理」，等待返回两份产物。

也可点击样例的「用样例试一试」直接载入样例参数。

### 6.4 结果位置与清理

平台侧：处理完成后可在页面上预览并下载 `watermarked.wav` 与 `report.json`。

服务端：产物写入临时目录（默认 `$TMPDIR/ssvr_platform_files`，可用环境变量 `PLATFORM_SCRATCH_DIR` 改写），**保留 1 小时后自动删除**（`PLATFORM_FILE_TTL`，单位秒）。用户取消等待会中断前端请求，服务端本次任务随即停止；已落盘的临时文件仍按 TTL 清理，不需要手动删除。

### 6.5 接口契约

- 方法配置文件：[public/methods/ssvr_tfjf_speech_watermark.json](public/methods/ssvr_tfjf_speech_watermark.json)
- 适配端点：`POST http://1.94.232.200/api/platform/process`
- 请求：`multipart/form-data`，字段 `audio`（文件）、`method_id`（字符串）、`parameters`（JSON 字符串）
- 成功响应：`{"message": "...", "artifacts": [{"kind", "label", "filename", "url"}]}`
- 失败响应：非 2xx 状态码 + `{"error": "用户可读的错误说明"}`
- 端点自描述：`GET /api/platform/manifest`（返回参数名、类型、默认值、范围与攻击选项）

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| THCHS-30 语音嵌入不可感知水印 | [input_thchs30_a19_233.wav](public/samples/ssvr_tfjf_speech_watermark/input_thchs30_a19_233.wav) | [output_watermarked.wav](public/samples/ssvr_tfjf_speech_watermark/output_watermarked.wav) | `payload=LEGIT-2026, sampling_interval=8, embed_depth=0.3, adaptive_depth=true, attack=none` | 试听无明显差异；波形差分显示扰动集中在语音主要能量段；[report_watermarked.json](public/samples/ssvr_tfjf_speech_watermark/report_watermarked.json) 给出 SNR 21.2971 dB / PESQ 2.6006 / BER 0.00% / 422 bit 装入 422 帧 / 载荷容量 50 bps |
| 同一语音经 MP3 重编码后的存活情况 | [input_thchs30_a19_233.wav](public/samples/ssvr_tfjf_speech_watermark/input_thchs30_a19_233.wav) | [output_watermarked_mp3attacked.wav](public/samples/ssvr_tfjf_speech_watermark/output_watermarked_mp3attacked.wav) | 同上，但 `attack=MP364` | 64 kbps 重编码引入量化噪声并抬高 BER，但载荷文本仍被完整还原，盲检测仍判定为「检测到水印」；见 [report_mp3attacked.json](public/samples/ssvr_tfjf_speech_watermark/report_mp3attacked.json) |

两组样例的输出文件均由**在线服务对同一输入文件真实处理后保存**，不是手工制作。

## 8. 验证与已知限制

### 已执行的测试与结果

| 验证项 | 方式 | 结果 |
| --- | --- | --- |
| 公网一键演示 | `curl http://1.94.232.200/api/demo` | SNR 21.2971 dB、PESQ 2.6006、BER 0.00%、422 bit / 422 帧、11 行攻击结果 |
| 攻击仿真全量 | `GET /api/simulate` | 25 行（14 常见 + 10 失同步 + WECHAT×2）全部返回 |
| 盲提取闭环 | 嵌入 → 下载 → 再上传检测 | 载荷还原为 `LEGIT-2026`，判决「检测到水印」，偏离占比 1.0（阈值 0.5） |
| 平台契约 | 公网 `multipart/form-data` 实测 | HTTP 200 + `Access-Control-Allow-Origin: *`；产物可直接下载；错误入参返回 400 + `{"error": ...}` |
| 云端 7 项自检 | `scripts/check_cloud.py` | 7/7 PASS，退出码 0 |
| 前端可用性 | 浏览器逐页签点选 + F12 控制台 | 5 个页签全部可用，0 报错 0 警告 |
| 平台前端契约 | `npm test`、`npm run build` | 通过（见本 PR 描述） |

### 接口当前是否可用

`http://1.94.232.200/api/platform/process` 当前**在线可用**，接口形态为 HTTP（80 端口）。该实例为按需计费（1.7518 元/小时），若临时关闭需重新开机。

### 已知问题与尚未实现的部分

1. **没有 HTTPS 端点**。若平台最终以 HTTPS 页面部署，浏览器会拦截 HTTP 混合内容请求。规避方式：由平台侧或服务侧加一层 HTTPS 反向代理后，把方法 JSON 的 `adapter.endpoint` 改为 `https://…`；本 PR 已按 HTTP 提供，并在方法说明中写明该限制。
2. **PESQ 在 Windows 上不可用**。`pesq` 是 C 扩展，无 MSVC 编译环境时安装失败；此时 PESQ 显示为空，SNR / BER 不受影响。Ubuntu 与在线服务均已验证 PESQ 正常。
3. **失同步类攻击的 BER 明显偏高**。重采样与时间伸缩会破坏逐帧对齐，论文本身也指出这是该类方法的主要局限，本组未做同步补偿。
4. **判决层权重不在本仓库**。按平台规范权重由算法服务管理；本地仅判决层相关实验需要它。
5. **数据集不随仓库提交**。THCHS-30 全量约 6 GB，仅提交 1 条样例音频；完整数据请用 `scripts/prepare_data.py`，或从本组网盘包下载（见第 1 节「资源下载」）。
6. **取消请求后服务端任务的收尾依赖 TTL**。当前实现不保证被中断的任务立即删除临时文件，最长保留 1 小时。

## 9. 附加文档

本组全部说明文档均在根目录 README 中提供可点击入口；Word 报告、演示手册与汇报 PPT 已随本分支提交，可直接下载：

- [项目报告（Word 交付件）](algorithms/ssvr_tfjf_speech_watermark/docs/项目报告_合并版.docx)
- [汇报 PPT（14 页）](algorithms/ssvr_tfjf_speech_watermark/docs/SSVR-TFJF-语音水印复现汇报.pptx)
- [线下演示与部署手册（Word 交付件）](algorithms/ssvr_tfjf_speech_watermark/docs/线下演示与部署操作手册.docx)
- [本组算法子项目完整说明（工程结构、接口清单、实验命令）](algorithms/ssvr_tfjf_speech_watermark/README.md)
- [项目报告（论文背景 → 方法 → 实验 → 偏差分析）](algorithms/ssvr_tfjf_speech_watermark/docs/项目报告.md)
- [论文逐格对照复现报告](algorithms/ssvr_tfjf_speech_watermark/docs/复现报告.md)
- [线下演示与华为云部署操作手册](algorithms/ssvr_tfjf_speech_watermark/docs/线下演示与部署操作手册.md)
- [华为云部署指南](algorithms/ssvr_tfjf_speech_watermark/deploy/华为云部署指南.md)
- [汇报逐字稿（14 页 PPT 逐页台词 + 备用问答）](algorithms/ssvr_tfjf_speech_watermark/docs/汇报逐字稿_PPT到演示.md)
- [演示脚本与台上操作步骤表](algorithms/ssvr_tfjf_speech_watermark/docs/演示脚本_台上操作步骤表.md)
- [线下演示自检清单](algorithms/ssvr_tfjf_speech_watermark/docs/线下演示自检清单.md)
- [提交操作手册（逐步照做版）](algorithms/ssvr_tfjf_speech_watermark/docs/提交操作手册_逐步照做.md)
- [实验结果表与配图目录](algorithms/ssvr_tfjf_speech_watermark/results/)（含 `snr_pesq_grid.csv`、`ber_common_attacks.csv`、`ber_desync_attacks.csv`、`baseline_compare.csv`、`ssvr_stats.csv` 与 8 张配图）
- [算法研究平台原始说明（baseline）](docs/platform_overview.md)

平台侧文档：[算法接入规范](docs/算法接入规范.md) · [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [接入自查清单](docs/接入自查清单.md) · [使用说明](docs/使用说明.md)
