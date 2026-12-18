# 第A059组-IO-RAE 音频隐私保护

- 负责人及唯一成员　吴京澎（[@Zhangsan956](https://github.com/Zhangsan956)）
- 方法 ID　`group_a059_io_rae`
- 选题　IO-RAE: Information-Obfuscation Reversible Adversarial Example for Audio Privacy Protection

研究目标是在替换录音局部短语后保留可试听语音，并允许授权者还原原始文件。统一平台支持在浏览器里试听原音、运行真实保护、下载可恢复 FLAC，以及复核恢复后的 WAV。

## 论文与实现范围

[Jiajie Zhu 等，IO-RAE，AAAI 2026](https://arxiv.org/abs/2601.01239)。原论文为闭源选题，本组独立实现课程对照流程。对照采用静音、自适应衰减和可听替换。利用 MiniLM 文本排序、Qwen 候选生成、词典过滤、上下文重排和 MFA 进行离线真实语音实验。论文的定向 CSA 和基于识别损失的选词仍是复现缺口。本组新增的 FLAC 与二阶预测压缩属于可逆封装扩展。第三方音频和模型出处见[算法 README](algorithms/group_a059_io_rae/README.md)。

## 助教运行

准备 **Node.js 22 LTS、Python 3.12**，然后获取 A059 提交分支。第一次运行会下载 UI 和 Python 依赖。

```bash
git clone --branch group_a059_submission --single-branch https://github.com/Zhangsan956/algorithm_research_frontend.git
cd algorithm_research_frontend
```

也可以在 [A059 提交分支](https://github.com/Zhangsan956/algorithm_research_frontend/tree/group_a059_submission)选择 **Code → Download ZIP**。解压后从项目根目录开始。

**终端一**启动 A059 后端：

```powershell
cd algorithms/group_a059_io_rae
py -3.12 run_course.py
```

Ubuntu 或 macOS 把 `py -3.12` 换成 `python3.12`。后端在 `http://127.0.0.1:8765`。英文短语定位可在后端命令加 `--with-asr`，首次下载 [固定版本 tiny.en 权重](https://huggingface.co/Systran/faster-whisper-tiny.en/tree/0d3d19a32d3338f10357c0889762bd8d64bbdeba)，也可使用 `--model-dir` 指定已有权重目录。课程平台的样例已标注时间区间，直接运行即可。

**终端二**从仓库根目录启动课程平台：

```bash
npm install
npm run dev -- --strictPort
```

打开 [A059 本地平台页面](http://127.0.0.1:5173/#/methods/group_a059_io_rae)。选择「真人语音替换」样例，点击「用样例试一试」，再点「开始处理」。试听保护后的 WAV，并下载 `recoverable.flac`。把该 FLAC 上传至同一方法，切换到「恢复原始 WAV」，点击运行，下载恢复音频及 SHA-256 校验记录。也可直接使用第二组「从 FLAC 中精确恢复」样例。

| 字段 | 含义 |
| --- | --- |
| `audio` | 保护时上传 16 kHz 单声道 PCM16 WAV，最多 8 MiB。恢复时上传本方法生成的完整 FLAC，最多 16 MiB |
| `mode` | `protect` 执行替换并生成恢复载体，`recover` 恢复原始 WAV |
| `start`、`end` | 保护区间，单位为秒，样例为 3.13 至 4.53。恢复模式忽略区间 |
| 保护输出 | 可试听的 `protected.wav` 和单文件 `recoverable.flac` |
| 恢复输出 | `restored.wav` 与含 SHA-256 的 `recovery.json` |

平台适配使用内置公开演示口令和预置的英文替代短语 `being found`。请使用公开或获授权的演示素材。需要自选替换音频或实际恢复口令时使用[算法命令行入口](algorithms/group_a059_io_rae/README.md#真实语音与-flac-恢复)。运行结果保存在本地服务的内存里，链接十分钟后失效。清空界面即停止使用当前浏览器引用。取消请求会停止等待，已经启动的短任务可能在服务端执行完毕。

## 实际样例和验收

| 输入 | 对应输出 | 观察 |
| --- | --- | --- |
| [原始录音](public/samples/group_a059_io_rae/original.wav) | [公开语音](public/samples/group_a059_io_rae/protected.wav)、[FLAC 载体](public/samples/group_a059_io_rae/recoverable.flac) | 3.13 至 4.53 秒的原短语 `notorious narwhale` 被可听替换 |
| [同一 FLAC 载体](public/samples/group_a059_io_rae/recoverable.flac) | [恢复的原始 WAV](public/samples/group_a059_io_rae/restored.wav) | 与原始 WAV 逐字节一致 |

`npm test` 检查平台契约，`npm run build` 验证前端构建。在算法目录运行 `python run_course.py --check`，自动启动临时服务并核对上传、跨域、结果下载、恢复及无效输入。附加 `--experiments` 复核 48 条真人录音、720 条识别记录和 192 组容量条件。统计结论限于所用的公开朗读英语样本及评测配置。平台主流程不依赖云主机公网网页或 VPN。

## 附加材料

- [课程平台原始 README](docs/平台原始README.md)

- [算法源码及独立运行](algorithms/group_a059_io_rae/README.md)
- [统一前端配置](public/methods/group_a059_io_rae.json)
- [演示与问答](docs/A059-验收演示.md)
- [华为云验收日志](algorithms/group_a059_io_rae/evaluation/huawei-verification.txt)
- [加分实验图](algorithms/group_a059_io_rae/evaluation/bonus/comparison.png)和[逐例数据](algorithms/group_a059_io_rae/evaluation/bonus/context_plus.csv)
- [7 分钟验收 PPT 与逐页讲稿](docs/A059-IO-RAE-7min.pptx)
