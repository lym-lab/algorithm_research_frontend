# 单人组：高效音频水印算法复现与 LER-QIM 改进

## 1. 小组与项目

| 信息 | 内容 |
| --- | --- |
| 组号 | 未分配组号（单人小组） |
| 选题名称 | 高效音频水印算法复现与 LER-QIM 改进 |
| 成员 | 张琦，学号 1120242677，GitHub：ssssssss111-cmd |
| 分工 | 独立完成论文复现、算法实现、平台接入、实验、文档与部署 |
| 方法 ID | `audio_watermark_lerqim` |
| 本组仓库与分支 | <https://github.com/ssssssss111-cmd/algorithm_research_frontend>，分支 `main` |

本方法对 WAV 音频嵌入不可感知版权水印，输出带水印音频和盲提取验证报告。实现源于论文 DWT、DTMT、MLNCML 和能量 QIM 的音频盲水印流程，并针对真实平台音量归一化造成的绝对能量量化失效，加入尺度不变的 LER-QIM 改进。

- **在线演示系统（浏览器直接打开）：** <http://1.95.81.132/>
- **平台算法接口（仅支持 POST multipart/form-data）：** `http://1.95.81.132/platform/process`

## 2. 论文与代码来源

- 论文：M. Yamni, H. Karmouni, M. Sayyouri, H. Qjidaa. *Efficient watermarking algorithm for digital audio/speech signal*. Digital Signal Processing, 120 (2022) 103251. DOI: [10.1016/j.dsp.2021.103251](https://doi.org/10.1016/j.dsp.2021.103251)
- 基础仓库：[lym-lab/algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)
- 本组算法代码：[algorithms/audio_watermark_lerqim/README.md](algorithms/audio_watermark_lerqim/README.md)
- 第三方许可证：本项目算法代码采用 MIT License；基础平台原有代码按原仓库声明使用。论文本身不随项目分发。

原论文为闭源论文。公开资料可确认 DWT、DTMT、MLNCML 和能量 QIM 的组合；未公开的小波基、帧长、DWT 层数与 MLNCML 参数在本实现中显式固定为：D4 小波、512 点帧、4 级 DWT、Δ=0.20、LER-QIM 步长 s=0.45、16 格点 MLNCML、160 步预热。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 论文基线：DWT + DTMT + MLNCML + 能量 QIM | 已完成 | `src/transforms.mjs`、`src/mlncml.mjs`、`src/watermark.mjs`；`node cli.mjs verify` |
| 改进 LER-QIM 对数能量比量化 | 已完成 | `src/watermark.mjs`；非单位增益 BER=0 |
| WAV 输入输出、文本、长度与 CRC-16 | 已完成 | `src/audio.mjs`、`src/watermark.mjs`；`/platform/process` |
| 平台 HTTP 接口与跨域 | 已完成 | `server.mjs`、`src/platform-adapter.mjs`；multipart + artifacts 响应 |
| 小规模控制变量实验 | 已完成 | 4 音频 × 3 种子 × 17 扰动；`algorithms/audio_watermark_lerqim/results/experiment-results.json` |
| 大规模复核实验 | 已完成 | 38 音频 × 3 种子 × 12 场景；`algorithms/audio_watermark_lerqim/results/large-validation-results.json` |
| 华为云在线服务 | 已完成 | <http://1.95.81.132/>；接口 `http://1.95.81.132/platform/process` |

相对 baseline 的主要改动：

1. 增加文本封装、CRC-16 校验和可配置参数；
2. 将 MLNCML 参数改为由密钥哈希显式派生；
3. 增加 LER-QIM，用偶阶/奇阶矩能量比替换绝对能量量化；
4. 增加平台要求的 multipart HTTP 接口、CORS 和 JSON artifacts 响应；
5. 增加 17 类扰动实验、消融实验和 38 段音频大规模复核。

## 4. 输入、输出与参数

### 输入

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频 WAV（`audio/wav`、`audio/x-wav`） | 是 | 最大 25 MB，时长不超过 90 秒，最终混为单声道 16-bit PCM |

### 参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `algorithm` | select | `improved`；`baseline` / `improved` | 选择论文基线或改进 LER-QIM |
| `watermark_text` | text | `JFK-2026`；UTF-8 ≤240 字节 | 要嵌入的版权文本 |
| `key` | text | `course-demo-key`；≤128 字符 | 生成 MLNCML 密钥流和载荷填充 |
| `frame_length` | integer | `512`；256–2048 | 每帧采样点数 |
| `dwt_levels` | integer | `4`；2–5 | DWT 分解层数 |
| `delta` | number | `0.20`；0.05–0.80 | 基线能量 QIM 步长 |
| `log_ratio_step` | number | `0.45`；0.15–1.20 | LER-QIM 对数比值量化步长 |

### 输出

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 水印音频 `watermarked.wav` | 16-bit PCM WAV | 嵌入水印后的可播放音频 |
| `watermark_report.json` | JSON | 算法、参数、输入信息、SNR/PSNR、CRC 提取结果 |

接口成功响应包含两个 artifacts，结果文件保存在服务内存 10 分钟；过期后自动清理。请求取消不会保留任务。

## 5. 环境与安装

- 前端平台：Node.js 22 或更新 LTS；依赖由基础仓库的 `package.json` 和 `pnpm-lock.yaml` 管理。
- 算法服务：Node.js ≥ 20，零第三方依赖，无需 `npm install`。
- 已执行算法 `node cli.mjs verify`，六项全部通过。
- 算法没有神经网络权重，不需要权重下载。全部参数在 `algorithms/audio_watermark_lerqim/models/model-config.json`。

## 6. 启动与运行

### 6.1 在线演示与算法服务

本组方法配置的远程接口为：

```text
http://1.95.81.132/platform/process
```

在线服务已部署在华为云 ECS。如需本地启动算法服务：

```bash
cd algorithms/audio_watermark_lerqim
node server.mjs
# 默认监听 http://0.0.0.0:3000
```

本地调试时需把方法配置中的 `adapter.endpoint` 临时改为 `http://127.0.0.1:3000/platform/process`。

### 6.2 启动平台前端

在本仓库根目录：

```bash
npm install
npm run dev
```

浏览器打开终端显示的本地地址（通常为 `http://127.0.0.1:5173`），在方法集合中选择：

```text
音频盲水印：DWT-DTMT-MLNCML 与 LER-QIM
```

方法配置入口：[public/methods/audio_watermark_lerqim.json](public/methods/audio_watermark_lerqim.json)

### 6.3 第一次运行

1. 打开方法详情页；
2. 使用样例“JFK 语音盲水印示例”，或上传 `public/samples/audio_watermark_lerqim/input.wav`；
3. 保持默认参数：`algorithm=improved`、`watermark_text=JFK-2026`、`key=course-demo-key`、`frame_length=512`、`dwt_levels=4`、`delta=0.2`、`log_ratio_step=0.45`；
4. 点击“开始处理”；
5. 页面应返回水印音频与验证报告。音频可播放、可下载；报告中 `extraction.valid=true`、`text="JFK-2026"`。

## 7. 样例与实际结果

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| JFK 语音盲水印 | [input.wav](public/samples/audio_watermark_lerqim/input.wav) | [output.wav](public/samples/audio_watermark_lerqim/output.wav) | 默认 improved 参数 | 可试听水印前后音频，差异很小；SNR 约 30.22 dB |
| 提取验证报告 | [input.wav](public/samples/audio_watermark_lerqim/input.wav) | [report.json](public/samples/audio_watermark_lerqim/report.json) | 默认 improved 参数 | CRC 通过，恢复文本 `JFK-2026` |

样例输出由对应的输入音频通过本方法实际生成。

## 8. 验证与已知限制

### 已执行验证

- 算法核心：`node cli.mjs verify` 六项全部通过：DWT/DTMT 重构、基线/改进无攻击 BER=0、0.7× 增益对照；
- 平台配置：`validateManifest` 校验通过；
- 平台工程：`npm test`、`npm run build` 结果见提交前执行记录；
- 远程接口：真实 JFK WAV 通过 multipart 调用 `/platform/process`，返回 2 个 artifacts，提取 CRC 通过；
- 基础实验：4 音频 × 3 种子 × 17 扰动；
- 大规模复核：38 音频 × 3 种子 × 12 场景，共 228 次嵌入、2736 次扰动提取。

### 实验结果摘要

- 小样本：基线平均 SNR 32.98 dB；改进 26.12 dB；非单位增益基线 72/72 次失效、改进 72/72 次 BER=0；平台压缩代理 45.98%→1.77%，12/12 胜；
- 大规模复核：无攻击 228/228 次 BER=0；非单位增益改进 684/684 次 BER=0；平台代理 104/114 胜，平均 BER 41.58%→8.58%，10 次在混合信号上退步。

### 已知限制

- 原论文闭源，参数为依据公开资料做的等价实现；
- 仅接收 WAV，不直接接收 MP3/M4A；
- LER-QIM 对全局音量增益稳定，但 AWGN 20 dB、8-bit 重量化、裁剪失步和部分混合信号不占优；
- CRC-16 要求完整载荷零错误，长文本在少量误码下仍可能失败；
- 远程接口当前为 HTTP，基于华为云公网 IP；平台本地开发可用，HTTPS 部署需后续配置域名和 TLS；
- 结果文件存内存 10 分钟，服务重启后不保留。

## 9. 附加文档

- [完整算法服务说明](algorithms/audio_watermark_lerqim/README.md)
- [小样本实验 JSON](algorithms/audio_watermark_lerqim/results/experiment-results.json)
- [小样本实验汇总 CSV](algorithms/audio_watermark_lerqim/results/experiment-summary.csv)
- [大规模复核 JSON](algorithms/audio_watermark_lerqim/results/large-validation-results.json)
- [大规模复核汇总 CSV](algorithms/audio_watermark_lerqim/results/large-validation-summary.csv)
- [平台算法接入规范](docs/算法接入规范.md)
- [平台算法提交指南](docs/算法提交指南.md)
- [平台接入自查清单](docs/接入自查清单.md)
