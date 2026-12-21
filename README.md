# 第A003-007-040组：语音水印与主动防御

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第A003-007-040组 |
| 选题名称 | 语音水印与主动防御 |
| 成员 | 龚让（GitHub: [cixing5g](https://github.com/cixing5g)）——A040 / A003 复现、服务接入、实验与文档；朱雨东（GitHub: [eastwind31415](https://github.com/eastwind31415)）——A007 复现与训练、推理交接 |
| 方法 ID | `a040_latentmark`、`a003_voiceguard`、`a007_audioqr` |
| 本组仓库与提交分支 | [cixing5g/algorithm_research_frontend @ submission](https://github.com/cixing5g/algorithm_research_frontend/tree/submission) |

本组复现并接入了三个语音内容保护方法：**A040 · Latent-Mark** 在神经编解码器的潜空间里给语音嵌入抗压缩的零比特水印，回答"这段音频有没有被标记过"；**A003 · SampleMask / SpeakerMask** 是主动防御，在人耳可接受的失真预算内改写频谱上最敏感的频窗，让攻击者用你的声音合成的克隆语音不再像你；**A007 · AudioQR** 是多比特神经音频水印，把 50 位载荷按 0.37 秒一块嵌入波形并从中读取。三者共用同一个 FastAPI 服务，前端上传音频、调参、拿到结果（音频 + 报告）。

## 2. 论文与代码来源

- **A040 论文**：*Latent-Mark: An Audio Watermark Robust to Neural Codec Compression*，Yen-Shan Chen, Shih-Yu Lai, Ying-Jung Tsou, Yi-Cheng Lin, Bing-Yu Chen, Yun-Nung Chen, Hung-yi Lee, Shang-Tse Chen，Interspeech 2026，[arXiv:2603.05310](https://arxiv.org/abs/2603.05310)；开源实现 [yenshan0530/Latent-Mark](https://github.com/yenshan0530/Latent-Mark)（MIT），本组锁定提交 `300a5509659b94afaba9da723cae32bb40e92969`。
- **A003 论文**：*Protecting Your Voice from Speech Synthesis Attacks*，Zihao Liu, Yan Zhang, Chenglin Miao，ACSAC 2023（Distinguished Paper Award），[DOI 10.1145/3627106.3627183](https://doi.org/10.1145/3627106.3627183)；开源实现 [projectcejorp/project](https://github.com/projectcejorp/project)，本组锁定提交 `5b1b25df417708406e57922eae8920c00d56dd06`。
- **A007 论文**：*AudioQR: Deep Neural Audio Watermarks For QR Code*，IJCAI 2023（[论文页](https://www.ijcai.org/proceedings/2023/687)）；上游仓库 [xinghua-qu/AudioQR](https://github.com/xinghua-qu/AudioQR)，本组由组员完成复现、训练与推理交接（代码在 [algorithms/a007_audioqr/](algorithms/a007_audioqr/A007交接说明.md)）。
- **本组算法代码位置**：[algorithms/](algorithms/README.md)（统一服务 `algorithms/server/`、脚本 `algorithms/scripts/`、对上游的补丁 `algorithms/patches/`、A007 复现代码 `algorithms/a007_audioqr/`）。
- **额外用到的第三方组件**（用于对照实验与替代模型）：SNAC、Descript Audio Codec、AudioSeal、WavMark、SilentCipher、Resemblyzer、官方 AdaIN-VC 预训练权重（[jjery2243542/adaptive_voice_conversion](https://github.com/jjery2243542/adaptive_voice_conversion) 的 `is19/vctk_model.ckpt`）。模型权重均不随仓库提交，见第 5 节获取方式。
- **第三方许可证**：Latent-Mark 为 MIT；A003 仓库的补丁仅以 diff 形式给出、不重分发源码。第三方论文与项目均已在文档中署名。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| A040 水印嵌入 / 检测 / 模拟攻击（SNAC 三档 + 四种 DSP 攻击） | 已完成 | [a040_service.py](algorithms/server/a040_service.py)，`POST /a040/process`，样例见第 7 节 |
| A040 零分布校准（30 条干净语音，mu/sigma/tau 落盘复用） | 已完成 | [calibrate_a040.py](algorithms/server/calibrate_a040.py)，结果 [state/calib_snac_24_cluster_k1.5.pkl](algorithms/server/state/calib_snac_24_cluster_k1.5.pkl)，无需每请求重算 |
| A040 四变体（Cluster/PCA/Random/Joint）与七个方法对照 | 已完成 | 官方 `benchmark.py` 分批跑（[run_bench_batched.sh](algorithms/scripts/run_bench_batched.sh)），结果见 [docs/experiments.md](docs/experiments.md) |
| A040 十种真实平台处理链 + 响度归一化改进验证 | 已完成 | [bonus_chain.py](algorithms/server/bonus_chain.py)，图表 [chain_survival.png](docs/results/chain_survival.png) |
| A003 SampleMask 单条语音主动防御（search + 掩码应用） | 已完成 | [a003_service.py](algorithms/server/a003_service.py)，`POST /a003/process`；上游 4 文件补丁见 [a003_acsac.diff](algorithms/patches/a003_acsac.diff) |
| A003 绕过失效数据链接：改用官方 AdaIN-VC 权重（论文 5.1 节同款） | 已完成 | [download_a003_chou_model.sh](algorithms/scripts/download_a003_chou_model.sh) + [a003_chou_model_config.yaml](algorithms/patches/a003_chou_model_config.yaml)；state_dict 0 缺失 0 多余，示例 QI 0.746 ≈ README 0.743 |
| A003 多说话人评估（6 位可攻击说话人）与 SpeakerMask 说话人级策略 | 已完成 | [eval_a003.py](algorithms/server/eval_a003.py)、[spkmask_a003.py](algorithms/server/spkmask_a003.py)；图表 [multispeaker.png](docs/results/multispeaker.png)、[spkmask_compare.png](docs/results/spkmask_compare.png) |
| A007 复现与训练（组员）：6,000 步训练、留出集评估、推理交接 | 已完成 | [A007交接说明.md](algorithms/a007_audioqr/A007交接说明.md)、`algorithms/a007_audioqr/train.py`、`metrics/`（训练日志与评估 CSV） |
| A007 接入：`/a007/process` 适配器（embed 写入并自检 / extract 仅提取） | 已完成 | [a007_service.py](algorithms/server/a007_service.py)、[audioqr_infer.py](algorithms/a007_audioqr/audioqr_infer.py)、`POST /a007/process`；样例 LJSpeech 见第 7 节 |
| 前端接入：方法配置、索引、真实输入输出样例、统一服务与 CORS | 已完成 | [a040_latentmark.json](public/methods/a040_latentmark.json)、[a003_voiceguard.json](public/methods/a003_voiceguard.json)、[a007_audioqr.json](public/methods/a007_audioqr.json)、[index.json](public/methods/index.json)、`public/samples/` |

**对 baseline 的修改**：A040 不修改算法本体（`latentmark.py` 一行未动），只加适配层；A003 对上游 `acsac/` 的 4 个文件打了兼容性补丁（设备硬编码、librosa 0.11 接口、空列表崩溃保护、`--max_epochs` / `--tau` 参数），详见 [algorithms/README.md](algorithms/README.md)；另在环境内修了 Resemblyzer 的 `np.bool` 弃用问题。上游原文件备份为 `*.orig`，补丁可干净应用。

## 4. 输入、输出与参数

### a040_latentmark

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 音频（wav / flac / mp3 / m4a 等） | 是 | ≤ 25 MB；转单声道；超过 30 秒截断 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | select | `embed`（默认）/ `detect` | 嵌入并自检 / 只检测 |
| `codec_view` | select | `snac_24`（默认）/ `snac_32` / `snac_44` | 水印埋入的编解码器潜空间；输出采样率随视图 |
| `attack` | select | `none`（默认）/ `snac_24` / `snac_32` / `snac_44` / `gaussian` / `amplitude` / `lowpass` / `resample` | 对加水印音频施加一次攻击后复检 |
| `target_sdr` | number | 42（20–60） | 扰动预算 dB，越大越不可闻、抗压越弱 |
| `steps` | integer | 150（10–400） | 嵌入优化步数 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 加水印音频 | WAV | 嵌入水印后的音频（采样率与视图一致） |
| 攻击后音频 | WAV | 仅 `attack != none` 时返回 |
| 检测报告 | JSON | clean/marked/attacked 的归一化余量与检出布尔值、SNR、参数、耗时 |

### a003_voiceguard

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 音频（建议 16 kHz 以上单人语音） | 是 | ≤ 25 MB；建议 2–10 秒，超过 10 秒截断；转单声道 |
| `content_file` | 音频 | 否 | 驱动合成的"内容"语音；省略时用内置 `content.wav` |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `rounds` | integer | 2（1–16） | 搜索轮数；1 轮约 3.5 分钟，2 轮约 7 分钟（7 秒音频） |
| `repeat` | integer | 1（1–5） | 每候选合成次数（论文默认 5，演示建议 1） |
| `tau_d` | number | 0.06（0.02–0.2） | 失真容限：保护后语音与原声嵌入相似度下降上限 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 保护后音频 | WAV | 可直接公开发布的改写语音（24 kHz） |
| 防御后合成语音 | WAV | 攻击者拿到保护音频后合成的克隆语音 |
| 防御效果报告 | JSON | 防御前后 QI（Resemblyzer 余弦相似度）、阈值 0.683、攻击是否成功、选中的频窗掩码、耗时 |

### a007_audioqr

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 音频（任何常见格式；服务端统一转单声道、22.05 kHz、16 位 PCM） | 是 | ≤ 25 MB；至少 8,192 采样点（≈0.37 秒），超过 30 秒截断 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | select | `embed`（默认）/ `extract` | 写入 50 位并自检 / 仅提取第一块 50 位 |
| `bits` | text | 50 位 0/1 字符串（默认样例载荷） | 仅 `embed` 使用；必须恰好 50 位 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 带水印音频 | WAV | 22.05 kHz 单声道 16 位；每个完整块（8192 采样点）写入同一组 50 位 |
| 写入/提取报告 | JSON | 提交比特、提取比特、正确/错误位数、错位位置、误码率、块数、耗时 |

## 5. 环境与安装

- **已验证环境**：Windows 11（Git Bash）；Python 3.10（conda env `latentmark`）；PyTorch 2.1.0+cu121；RTX 4060 Laptop 8 GB（驱动 566.36）；CPU 20 核。算法也可在 CPU 运行（A040 明显更慢，A003 需设 `CUDA_VISIBLE_DEVICES=""`；A007 默认 CPU，约 1–2 秒/次）。
  A007 由组员在另一套环境训练（Windows 64 位、Python 3.12、RTX 5060、PyTorch/TorchAudio 2.8.0 + CUDA 12.8），推理包 [requirements-a007.txt](algorithms/a007_audioqr/requirements-a007.txt)；本组在 `latentmark` 环境只补装 `torch-audiomentations==0.12.0`、`torchmetrics==1.8.2` 后实测可跑。
- **依赖文件**：[algorithms/server/requirements.txt](algorithms/server/requirements.txt) + [setup_a040_env.sh](algorithms/scripts/setup_a040_env.sh)（Windows 手工复刻官方 `setup_env.sh`，Linux 上把 conda 路径改一下即可）。
- **权重与数据**（均不随仓库提交）：
  - **A007 AudioQR 6,000 步推理权重**（`weights/audioqr-6000-inference.pth`，约 252 MB）：请从网盘下载后放到 `algorithms/a007_audioqr/weights/`。链接：[百度网盘 audioqr-6000-inference.pth](https://pan.baidu.com/s/1QIeqYdZgikKGtzsBcyWVfA?pwd=iarr)（提取码：iarr）；
  - SNAC 24/32/44 kHz：首次运行自动下载，默认经镜像 `HF_ENDPOINT=https://hf-mirror.com`；
  - Chou's AdaIN-VC（A003 必需，约 34 MB）：`bash algorithms/scripts/download_a003_chou_model.sh`；
  - DAC / AudioSeal / WavMark / SilentCipher（仅对照实验需要）：下载缓存位置见 `algorithms/scripts/run_bench_batched.sh` 注释；
  - 校准与测试语音：`algorithms/server/prepare_data.py` 从 Resemblyzer 仓库获取 LibriSpeech 片段（已附一份 A040 校准文件，可跳过）。

按顺序执行（在 `algorithms/` 目录下）：

```bash
git clone https://github.com/yenshan0530/Latent-Mark.git repos/Latent-Mark
git -C repos/Latent-Mark checkout 300a5509659b94afaba9da723cae32bb40e92969
git clone https://github.com/projectcejorp/project.git repos/a003
git -C repos/a003 checkout 5b1b25df417708406e57922eae8920c00d56dd06
git -C repos/a003 apply --directory=acsac "$(pwd)/patches/a003_acsac.diff"
bash scripts/download_a003_chou_model.sh
bash scripts/setup_a040_env.sh            # 或按脚本步骤手工建环境
```

## 6. 启动与运行

1. **启动算法服务**：

   ```bash
   cd algorithms
   PORT=8081 bash scripts/run_server.sh
   ```

   本机接口地址：`http://127.0.0.1:8081`（Windows 上 8000 端口常被 Hyper-V 保留，故用 8081）。**华为云已部署公网地址：`http://119.3.237.70:8081`**，三份方法 JSON 的 `adapter.endpoint` 已指向该地址；如换地址/端口，同步改三份 JSON。健康检查：`GET /health` → `{"status":"ok","methods":["a040_latentmark","a003_voiceguard","a007_audioqr"]}`。
   算法配置文件：[a040_latentmark.json](public/methods/a040_latentmark.json)、[a003_voiceguard.json](public/methods/a003_voiceguard.json)、[a007_audioqr.json](public/methods/a007_audioqr.json)。

2. **启动前端**：仓库根目录 `npm install && npm run dev`，打开终端显示的本地地址，在算法集合里选本组方法（已写入 `public/methods/index.json`）。

3. **第一次运行**：A040 选样例 `samples/a040_latentmark/input.wav`，参数保持默认（`embed / snac_24 / none / 42 / 150`）→ 返回加水印音频与检测报告。A003 选 `samples/a003_voiceguard/input.wav`，参数 `rounds=2 / repeat=1 / tau_d=0.06` → 本机约 6–7 分钟、华为云 T4 约 8 分钟后返回保护音频、防御后合成语音与报告（Griffin-Lim 相位随机，repeat=1 时结果有波动，未过阈值可增大 rounds）。A007 选样例 `samples/a007_audioqr/input.wav`，参数保持默认（`embed`、默认 50 位载荷）→ **约 10 秒**返回带水印 WAV 与写入/提取自检报告。

4. **结果位置与清理**：产物写到 `algorithms/server/outputs/<12位hex>/`，接口返回相对地址 `/files/<hex>/<文件>`（按接口地址解析），前端可直接预览/下载。服务启动时会清理超过 24 小时的旧输出；手动清理直接删除 `outputs/` 下的子目录即可。取消请求：前端取消只会断开浏览器请求，服务端已开始的搜索/优化会跑完但结果不返回。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| A040 朗读片段嵌入水印 | [input.wav](public/samples/a040_latentmark/input.wav) | [output.wav](public/samples/a040_latentmark/output.wav) | `embed / snac_24 / none / 42 / 150` | 听感无明显差别；报告中原始音频余量为负、加水印后为正 |
| A003 主动防御（VCTK p287） | [input.wav](public/samples/a003_voiceguard/input.wav) | [output.wav](public/samples/a003_voiceguard/output.wav) | `rounds=2 / repeat=1 / tau_d=0.06` | 同一句用 Chou 模型合成：QI 0.745 → 0.605，越过阈值 0.683，攻击由成功变失败 |
| A007 多比特水印（LJSpeech 留出片段） | [input.wav](public/samples/a007_audioqr/input.wav) | [output.wav](public/samples/a007_audioqr/output.wav) | `embed`，默认 50 位载荷 | 每个完整块写入同一组 50 位；重新提取第一块 44/50 位正确，错位位置见报告；批量 6,000 步权重无误码率 10.23% |

复现指标（完整表格见 [docs/experiments.md](docs/experiments.md)）：

- **A040 鲁棒性**（19 条 × 8 种攻击，snac_24 嵌入）：无攻击 1.000、高斯 1.000、重采样 0.789、snac_24 0.632、snac_32 0.368、**snac_44（域外）0.368**、幅度缩放 0.316、低通 0.316。
- **A040 七方法对照**（n=10）：只有 Latent 系列在 snac_24 压缩下存活（0.60–0.80）；AudioSeal / WavMark / SilentCipher 在 snac_24 下均为 0.00。
- **A040 真实平台链路**（29 条 × 10 链）：MP3/AAC 128k–64k 存活 1.000；增益 ×0.5（响度归一化本质）0.552 → 检测前 RMS 归一化后 0.931；AMR-NB 12.2k（微信语音）与 8 kHz 重采样为 0.000。
- **A003**：p287_005 rounds=1 得 0.696（未过线）、rounds=2 得 0.605（攻击失败）；自录野生音频 wild_02 0.718 → 0.595（失败）；LibriSpeech 6 位可攻击说话人 6/6 → 0/6；SpeakerMask（K=9，策略表 15 项）对 4 条未见语音 4/4 → 0/4，单条耗时 24–58 秒。
- **A007**（组员复现，12 条 LJSpeech 训练、14 条留出语音×3 片段×4 载荷 = 168 次/8,400 位）：6,000 步权重无失真误码率 **10.23%**、整串恢复 **0/168**；鲁棒解码器 10.17%，20 dB 高斯 10.04%，10 dB 高斯 10.62%；嵌入前后平均 SNR 9.83 dB；样例首块 44/50（12%）；本服务用自录 48 kHz 音频重采样后自检 46/50（8%）。

## 8. 验证与已知限制

- **已执行**：本地起服务 + 前端调用三方法全流程（含用 curl 模拟 multipart 请求）；`validateManifest` 通过；`npm test` / `npm run build` 通过；A040 五类攻击、七方法对照、平台链路；A003 SampleMask（官方示例 + 野生音频 + 多说话人）与 SpeakerMask；A007 嵌入/提取/错误参数/48 kHz 音频重采样实测。
- **接口状态**：已部署华为云 ECS（规格 `g6.xlarge.4`：4 vCPU / 16 GiB / 1×Tesla T4 16 GB，Ubuntu 22.04，PyTorch 2.1.0+cu121），公网地址 `http://119.3.237.70:8081`，三份 JSON 的 `endpoint` 已指向它；云端由 systemd 服务 `voice-protect.service` 托管并开机自启（见 [algorithms/scripts](algorithms/scripts)）。三个接口均已用真实音频做公网端到端验证。本机亦可 `PORT=8081 bash scripts/run_server.sh` 复现。
- **已知限制**：
  - A040 只在 LibriSpeech 一个数据集上评测，七方法对照 n=10（差一条就是 0.1）；Latent-Joint 的联合视图不含 snac_24，"0.0"属域外攻击，不能与 Cluster 直接比。
  - A040 是零比特水印，不能溯源；对纯音乐等与校准语音差异大的音频可能误判；AMR-NB / 8 kHz 链路上 0 存活且改进无效（4 kHz 以上频带被砍，信息丢失）。
  - A003 防御只针对 Chou's AdaIN-VC 替代模型；LibriSpeech 上 29 个候选仅 6 个 QI 原本高于 0.683，其余因域偏移攻击本就不成功；算法是搜索式的，默认 rounds=2 约 7 分钟，完整 16 轮 × repeat=5 为数小时；**SpeakerMask 目前是实验脚本（`spkmask_a003.py`），尚未接入 HTTP 服务与前端 JSON**。
  - A007 是 50 位多比特水印，但 6,000 步权重在留出集上**整串恢复 0/168**、误码率约 10%，只适合展示“写入—提取—误码/错位”链路，尚未达到稳定恢复载荷或扫码的水平；提取只读第一块 50 位，不能据此判断整段音频是否带水印；训练/测试都来自 LJSpeech 同一说话人，结论限于该设置；训练数据不足（12 条）与训练步数（6,000 步）是主要限制。

## 9. 附加文档

- [算法代码说明（目录结构、上游仓库与补丁、环境与启动）](algorithms/README.md)
- [实验记录（全部指标表与结论）](docs/experiments.md)
- 图表目录：[存活率](docs/results/survival.png)、[余量分布](docs/results/margins.png)、[处理前后频谱/残差](docs/results/compare_wild_01.png)、[七方法热力图](docs/results/compare_heatmap.png)、[七方法柱状图](docs/results/compare_bars.png)、[真实平台链路](docs/results/chain_survival.png)、[多说话人防御](docs/results/multispeaker.png)、[SpeakerMask 对比](docs/results/spkmask_compare.png)
- 上游补丁：[A003 兼容性补丁](algorithms/patches/a003_acsac.diff)、[Chou 模型 config](algorithms/patches/a003_chou_model_config.yaml)
- 平台原始文档（保留供参考）：[docs/使用说明.md](docs/使用说明.md)、[docs/算法接入规范.md](docs/算法接入规范.md)
