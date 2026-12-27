# 第N007/A037组：可证明说话人匿名化（DP-VOXLET）与实时流式抗语音克隆（VSMask）复现及改进

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 / 选题编号 | `N007`（论文一：DP-VOXLET）、`A037`（论文二：VSMask） |
| 选题名称 | 可证明说话人匿名化（DP-VOXLET）与实时流式抗语音克隆（VSMask）复现及改进 |
| 成员 | 王宇豪（学号：`1120241065`，GitHub：`kira3342289854-bot`，单人组独立完成全部算法复现、改进实验、接口适配与部署） |
| 方法 ID | `n007_dp_voxlet`、`a037_vsmask` |
| 本组仓库与提交分支 | https://github.com/kira3342289854-bot/algorithm_research_frontend （提交分支：`n007_a037_submission`） |

本项目针对零样本语音克隆带来的声纹隐私风险，完成了两类互补场景代表性论文的复现、问题排查与改进，并统一接入课程前端平台。其中，`n007_dp_voxlet` 面向离线语音公开共享场景，输入单人语音音频，在保留语义内容可懂度的前提下将说话人音色与基频转换为满足 $\mu$-高斯差分隐私（$\mu$-GDP）的其他虚拟说话人声音。`a037_vsmask` 面向实时网络语音通话场景，输入单人语音音频，在保持说话人本人自然音色可被听众正常辨认的前提下，通过因果滑动窗口预测网络与保持相位的频谱包络乘性滤波实时干扰零样本语音克隆模型。

## 2. 论文与代码来源

- **论文一（`N007`）**：*DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations*，Interspeech 2026（预印本：https://arxiv.org/abs/2608.30969 ，ISCA 页面：https://www.isca-archive.org/interspeech_2026/ngong26_interspeech.html ）。
- **论文二（`A037`）**：Wang Y, Guo H, Wang G, et al. *VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation*，Proceedings of ACM WiSec 2023: 239–250（论文链接：https://arxiv.org/abs/2305.05736 ）。
- **使用的 baseline / 开源项目及版本**：
  - `N007` 基于官方开源代码库 `uvm-plaid/dpvc`（MIT License）开展复现与修复，语音转换与验证依赖 `myshell-ai/OpenVoice`（V2，MIT License）、`ns3_codec`（NaturalSpeech 3 FACodec v2，`0.2.2`，MIT License）、`speechbrain/spkrec-ecapa-voxceleb`（`1.1.2`，Apache-2.0 License）及 `faster-whisper`（MIT License）。
  - `A037` 原论文无官方开源代码与预训练权重，核心网络、句首通用扰动头与频谱调制模块均由本文根据论文公式独立实现。训练监督与跨模型评测封装了 `AdaIN-VC`（Chou et al., 2019，MIT License）、`AutoVC`（Qian et al., 2019，MIT License）、`Real-Time-Voice-Cloning / SV2TTS`（Jia et al., 2018，MIT License）与 `OpenVoice V2`（MIT License）。
  - 统一前端基础平台：`lym-lab/algorithm_research_frontend`。
- **本组独立算法源码仓库与提交版本链接**：
  - `N007`（DP-VOXLET 源码与改进权重）：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/tree/bc0b966c73d7577c4cfb6b068b065fb25b7c6151 （commit `bc0b966`）
  - `A037`（VSMask 无源码复现与改进源码）：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/tree/26b489abb25d2b3501ed1ffbabfb2f1e4dd7e874 （commit `26b489a`）
- **第三方许可证与引用说明**：各上游开源组件均保留其原始 `LICENSE` 文件与版权声明，仅用于学术课程研究与复现验证。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| `N007` 基础复现与工程修复（修复 S3 权重 404 与 `<5s` 短语音 VAD 切分报错，复现 LibriSpeech 200 句主实验与消融） | 已完成 | `DP-VOXLET-Sou-Soo` 仓库 `code/dpvc/`、`code/run_anonymize.py`、`experiments/evaluate_eer_wer.py` |
| `N007` 改进一：修正 `dpvc/utils.py` 中重构项与 KL 散度归约尺度不一致（相差 1536 倍），以先验方差匹配线性缩放替代 $\pm 1$ 硬截断，消除 NS3 合成失真（WER 由 26.43% 降至 5.79%） | 已完成 | `DP-VOXLET-Sou-Soo` 仓库 `code/improved_dpvae.py`、`code/checkpoints_improved/`、`experiments/ext1_eval_comparison.py` |
| `N007` 改进二：修正全局 $L_2$ 敏感度直径 $2U$ 计算偏差，前置半音尺度基频高斯差分隐私平移（DP-Pitch），5 句嵌入平均验证 EER 由 4.67% 提高至 13.67% | 已完成 | `DP-VOXLET-Sou-Soo` 仓库 `code/dp_pitch.py`、`experiments/ext2_prosody_leakage_and_dppitch.py` |
| `A037` 无源码从零复现（可微 STFT/Mel 原相位逆变换、1.65 s 句首通用扰动头、勘误还原 8.39M 因果预测网络，VCTK 20 人复现 ASR 1.25%） | 已完成 | `VSMask-v2-Sou-Soo` 仓库 `code/constraints.py`、`code/predictive_net.py`、`experiments/exp2_eval_table1_ablation_waveguard.py` |
| `A037` 改进一与二：保持相位的频谱包络乘性滤波与静音门控（机制 A）+ 异性别说话人高斯分布 Bhattacharyya 距离（机制 C），OpenVoice V2 + Opus 16k 黑盒 ASR 由 54.2% 降至 8.3% | 已完成 | `VSMask-v2-Sou-Soo` 仓库 `code/vsmask_v2_core.py`、`experiments/exp_v2_step4_mech_c_sub8.py` |
| `A037` 改进三：静态/动态滤波分量分解与多说话人在线因果 FiLM 调制（机制 D），支持长静音停顿后语段保护与免注册中英文实时推理 | 已完成 | `VSMask-v2-Sou-Soo` 仓库 `code/vsmask_v2_mech_d.py`、`code/vsmask_v2_film_v2.py`、`experiments/exp_v2_step5_mech_d.py` |
| 课程统一前端平台 HTTP 接口适配、方法 JSON 配置、对比音频样例与契约自动化测试 | 已完成 | 本仓库 [public/methods/n007_dp_voxlet.json](public/methods/n007_dp_voxlet.json)、[public/methods/a037_vsmask.json](public/methods/a037_vsmask.json) 及两个算法仓库的 `POST /process` 接口 |
| 华为云纯 CPU 服务器部署验证（Nginx HTTPS + `systemd` 双服务守护） | 已完成 | 两个算法仓库 `deploy/` 目录一键脚本（支持本地 `127.0.0.1` 离线独立运行，不依赖云服务器常开） |

## 4. 输入、输出与参数

两个方法均接收单条语音文件输入（建议时长 1–15 秒，单声道或双声道均可，服务端自动重采样并归一化）。

### 4.1 输入字段（两个方法通用）

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_audio` | 音频（`audio/wav`, `audio/mpeg`, `audio/mp3`, `audio/flac`, `audio/ogg`, `audio/*`） | 是 | 单文件不超过 50 MB，时长建议不少于 0.6 秒 |

### 4.2 方法一（`n007_dp_voxlet`）参数与输出

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | `select` | 默认 `ns3_ext1`（可选 `ns3_ext1`, `ns3_ext1_dppitch`, `openvoice_official`, `ns3_official`） | 切换解耦语音转换模型及改进模块 |
| `sigma` | `number` | 默认 `5.0`，范围 `0`–`20`，步长 `0.5` | 6 维潜空间高斯噪声尺度 $\sigma$（越大隐私保护越强） |
| `mu_pitch` | `number` | 默认 `0.4`，范围 `0.1`–`5.0`，步长 `0.1` | 基频差分隐私参数 $\mu_{F0}$（仅 `ns3_ext1_dppitch` 模式生效） |
| `seed` | `integer` | 默认 `42`，范围 `0`–`2147483647` | 控制随机高斯噪声采样，保证结果可复现 |
| `run_analysis` | `boolean` | 默认 `true` | 是否同步运行 ECAPA-TDNN 声纹相似度、Whisper 转写并绘制对比图 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名化语音 | `WAV`（`audio`） | 隐藏原说话人音色并保留语义内容的匿名化语音 |
| 声学特征对比图 | `PNG`（`image`） | 原始语音与匿名语音的时域波形、PyWORLD 基频轨迹与对数梅尔频谱四联对比图（当 `run_analysis=true` 时返回） |
| 隐私与评测报告 | `JSON`（`json`） | 记录修正 $2U$ 口径下的 $\mu$-GDP 预算、理论 EER 下界、推理耗时、ECAPA 余弦相似度与转写文本 |

### 4.3 方法二（`a037_vsmask`）参数与输出

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `engine` | `select` | 默认 `v2_universal`（可选 `v2_universal`, `v2_mech_ac`, `orig_vsmask`, `robust_v1`） | 选择免注册通用模型、机制 A+C 模型或 2023 原版加性基线 |
| `speaker` | `select` | 默认 `p275`（可选 `p275`, `p254`, `p241`, `p252`, `p266`, `p264`, `p225`, `p228`） | 非通用模式下加载对应说话人的微调权重 |
| `alpha_db` | `number` | 默认 `12.5`，范围 `2.0`–`18.0`，步长 `0.5` | 频谱包络乘性滤波的最大对数增益幅度（dB） |
| `channel` | `select` | 默认 `opus16k`（可选 `clean`, `opus16k`, `opus12k`） | 调用服务端 `FFmpeg libopus` 模拟有损语音通信信道 |
| `run_clone_test` | `boolean` | 默认 `true` | 是否调用 2024 `OpenVoice V2` 对原声与受保护语音分别执行零样本克隆并给出 ECAPA 验证得分 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 受保护输出语音 | `WAV`（`audio`） | 叠加实时抗克隆调制（并经所选信道传输）后的输出语音，听众仍可听出原说话人音色 |
| 时频调制残差图 | `PNG`（`image`） | 原始梅尔谱、受保护梅尔谱与调制幅度残差三联图 |
| 原声克隆对照音频 | `WAV`（`audio`） | 未保护原始语音被 `OpenVoice V2` 零样本克隆生成的语音（当 `run_clone_test=true` 时返回） |
| 保护后克隆验证音频 | `WAV`（`audio`） | 受保护语音被 `OpenVoice V2` 克隆生成的语音，音色发生偏离（当 `run_clone_test=true` 时返回） |
| 流式耗时与抗克隆报告 | `JSON`（`json`） | 记录 400 ms 单窗推理耗时、实时倍率、STOI/PESQ/SNR 及克隆前后 ECAPA 相似度得分 |

## 5. 环境与安装

- **已验证环境**：
  - 操作系统：Windows 11（64-bit）及 Ubuntu 22.04 LTS
  - Python 与核心框架：`Python 3.10`、`PyTorch 2.5.1`、`torchaudio 2.5.1`、`FFmpeg 9.1`（需支持 `libopus`）
  - 前端运行环境：`Node.js v22.18.0`、`npm 10+`
  - 已验证硬件：Intel Core i9-13900H、32 GB 内存、NVIDIA RTX 4060 Laptop GPU（8 GB 显存，CUDA 12.4），同时已在无独立显卡的 4 vCPU / 8 GB 纯 CPU 云服务器上完成验证。
- **依赖文件位置**：
  - `DP-VOXLET-Sou-Soo/deploy/requirements_cloud.txt`
  - `VSMask-v2-Sou-Soo/deploy/requirements_cloud_cpu.txt`
- **模型权重下载来源与放置位置**：
  - 两个算法仓库均已将全部预训练与自训权重发布至各自仓库的 **GitHub Releases（`v1.0-weights`）**，并提供一键下载与校验脚本 `python deploy/download_weights.py --china-mirror`：
    - `N007` 权重发布页：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/tag/v1.0-weights （改进一重训 VAE 权重已内置于 `code/checkpoints_improved/`，大体积 `OpenVoice v2`、`NS3 FACodec` 与 `ECAPA-TDNN` 由脚本自动下载解压）
    - `A037` 权重发布页：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/tag/v1.0-weights （脚本自动下载解压至 `code/checkpoints/` 与 `code/target_models/weights/`）

按顺序执行的本地安装命令如下：

```bash
# 1. 安装并准备方法一（N007 DP-VOXLET）后端环境与权重
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo
conda create -n dp-voxlet python=3.10 ffmpeg pyworld einops -c conda-forge -y
conda activate dp-voxlet
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 若为无独立显卡的纯 CPU 机器，上一行请改用 --index-url https://download.pytorch.org/whl/cpu
pip install -r deploy/requirements_cloud.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
pip install --no-deps ns3_codec==0.2.2 speechbrain==1.1.2
pip install -e ./code/dpvc --no-deps
python deploy/download_weights.py --china-mirror
cd ..

# 2. 安装并准备方法二（A037 VSMask）后端环境与权重
git clone https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo.git
cd VSMask-v2-Sou-Soo
conda create -n vsmask python=3.10 ffmpeg -c conda-forge -y
conda activate vsmask
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 纯 CPU 机器同样可改用 --index-url https://download.pytorch.org/whl/cpu
pip install -r deploy/requirements_cloud_cpu.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
python deploy/download_weights.py --china-mirror
cd ..

# 3. 安装本统一前端仓库依赖
git clone -b n007_a037_submission https://github.com/kira3342289854-bot/algorithm_research_frontend.git
cd algorithm_research_frontend
npm install
```

## 6. 启动与运行

### 6.1 启动本地算法服务（两个终端分别监听 `8001` 与 `8002` 端口）

```bash
# 终端 1：启动 N007 DP-VOXLET 服务（监听 http://127.0.0.1:8001/process）
cd DP-VOXLET-Sou-Soo
conda activate dp-voxlet
python frontend/server.py --host 127.0.0.1 --port 8001

# 终端 2：启动 A037 VSMask 服务（监听 http://127.0.0.1:8002/process）
cd VSMask-v2-Sou-Soo
conda activate vsmask
python frontend/app.py --host 127.0.0.1 --port 8002
```

> 若使用远程或自定义端口，可在前端“接入算法”页面或直接修改配置文件中的 `adapter.endpoint` 字段。算法配置文件位置：
> - `N007`：[public/methods/n007_dp_voxlet.json](public/methods/n007_dp_voxlet.json)
> - `A037`：[public/methods/a037_vsmask.json](public/methods/a037_vsmask.json)

### 6.2 启动统一前端并执行第一次运行

```bash
# 终端 3：启动前端平台
cd algorithm_research_frontend
npm run dev
```

1. 打开终端打印的前端地址（默认 `http://localhost:5173/`），在“方法集合”中可看到 **“DP-VOXLET 可证明说话人匿名化与潜空间校正”**（`#/methods/n007_dp_voxlet`）和 **“VSMask 实时流式抗语音克隆与频谱包络调制”**（`#/methods/a037_vsmask`）。
2. 进入 `#/methods/n007_dp_voxlet`，点击样例卡片上的 **“用样例试一试”**（自动载入 `samples/n007_dp_voxlet/male_1188_original.wav` 与参数 `mode=ns3_ext1, sigma=5.0, seed=42`），点击 **“开始处理”**，等待完成后即可在页面直接播放匿名化音频、预览四联声谱图并下载 WAV/PNG/JSON 结果。
3. 进入 `#/methods/a037_vsmask`，点击样例 1 的 **“用样例试一试”**（自动载入 `samples/a037_vsmask/p275_raw.wav` 与参数 `engine=v2_mech_ac, speaker=p275, channel=opus16k, run_clone_test=true`），点击 **“开始处理”**，完成后可并排试听受保护语音、未保护原声被克隆结果与受保护语音被克隆结果。
4. **运行结果存储与清理方式**：`N007` 服务端临时结果保存在 `DP-VOXLET-Sou-Soo/outputs/web_jobs/<job_id>/`（自动只保留最近 30 次任务，旧任务自动清理）。`A037` 服务端临时会话保存在 `VSMask-v2-Sou-Soo/frontend/sessions/<session_id>/`（自动只保留最近 25 次会话，也可手动清空该目录）。

### 6.3 命令行离线运行入口

除 Web 接口外，两个算法仓库均支持命令行单句处理：

```bash
# N007 命令行匿名化
python DP-VOXLET-Sou-Soo/code/run_anonymize.py -i input.wav -o anon.wav --backend naturalspeech3 --sigma 5.0 --seed 42

# A037 命令行实时防克隆保护
python VSMask-v2-Sou-Soo/code/run_protect.py --input input.wav --output protected.wav --engine v2_universal
```

## 7. 样例与实际结果

本分支内置了 6 组真实算法生成的输入输出音频样例（总大小约 2.1 MB）：

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| `N007` 男声个案（NS3 + 改进一） | [male_1188_original.wav](public/samples/n007_dp_voxlet/male_1188_original.wav) | [male_1188_ns3_ext1_s5.wav](public/samples/n007_dp_voxlet/male_1188_ns3_ext1_s5.wav) | `mode=ns3_ext1, sigma=5.0, seed=42` | 说话人音色发生明显改变（ECAPA 余弦降至 `0.200`），语音清晰无爆音（单句 WER `0.0%`） |
| `N007` 女声个案（改进一 + DP-Pitch） | [female_1580_original.wav](public/samples/n007_dp_voxlet/female_1580_original.wav) | [female_1580_ns3_ext1_dppitch_s5.wav](public/samples/n007_dp_voxlet/female_1580_ns3_ext1_dppitch_s5.wav) | `mode=ns3_ext1_dppitch, sigma=5.0, mu_pitch=0.4, seed=42` | 同时改变音色嵌入与基频音高，满足修正 $2U$ 组合预算 $\mu_{\mathrm{total}}=0.566$（单句理论下界 `38.86%`） |
| `N007` 官方未修改 NS3 失真对照 | [male_1188_original.wav](public/samples/n007_dp_voxlet/male_1188_original.wav) | [male_1188_ns3_official_s5.wav](public/samples/n007_dp_voxlet/male_1188_ns3_official_s5.wav) | `mode=ns3_official, sigma=5.0, seed=42` | 对照展示改进前 $\pm 1$ 区间硬截断造成的明显爆音与失真（单句 WER `46.7%`） |
| `A037` 英文男声 p275（机制 A+C） | [p275_raw.wav](public/samples/a037_vsmask/p275_raw.wav) | [p275_protected_mech_ac.wav](public/samples/a037_vsmask/p275_protected_mech_ac.wav) | `engine=v2_mech_ac, speaker=p275, alpha_db=12.5, channel=opus16k` | 保留本人可辨识音色且静音段无底噪，经 Opus 16k 压缩后可将 OpenVoice V2 克隆相似度从 `0.501` 压至 `0.176`（`<0.25`） |
| `A037` 中文普通话（免注册在线 FiLM） | [zh_victim_raw.wav](public/samples/a037_vsmask/zh_victim_raw.wav) | [zh_victim_protected_universal.wav](public/samples/a037_vsmask/zh_victim_protected_universal.wav) | `engine=v2_universal, alpha_db=12.5, channel=clean` | 无需目标说话人预先微调注册（0 秒启动），跨语种迁移保护中文语音 |
| `A037` 英文女声 p266（机制 A+C） | [p266_raw.wav](public/samples/a037_vsmask/p266_raw.wav) | [p266_protected_mech_ac.wav](public/samples/a037_vsmask/p266_protected_mech_ac.wav) | `engine=v2_mech_ac, speaker=p266, alpha_db=12.5, channel=opus16k` | 女性说话人经异性别分布匹配滤波保护后听感自然，抵抗 Opus 16k 有损压缩与零样本克隆 |

## 8. 验证与已知限制

- **已执行的测试与结果**：
  1. 本仓库契约与构建测试：`npm test`（含 `index.json` 全部方法配置合法性校验与本地样例文件非空校验）通过，`npm run build` 生产构建通过。
  2. 算法后端真实联调测试：在本机分别启动 `8001`（`N007`）与 `8002`（`A037`）服务，按平台 `multipart/form-data`（`input_audio` + `method_id` + `parameters` JSON）发送真实音频，验证返回的 `artifacts` 音频、声谱图和 JSON 报告均可跨域读取与下载。
  3. 定量实验验证：`N007` 在 LibriSpeech 200 句测试集上将 NS3（$\sigma=5.0$）词错误率降至 `5.79%`、A-A EER 达 `39.00%`。`A037` 在 VCTK 8 人黑盒测试集（OpenVoice V2 + Opus 16 kbps）上将平均克隆攻击成功率由原版 `54.2%` 降至 `8.3%`，PESQ 达 `2.65`。
- **接口可用性与访问条件**：配置文件默认指向本地 `http://127.0.0.1:8001/process` 与 `http://127.0.0.1:8002/process`，按第 5、6 节下载权重并启动本地 Python 服务后即可离线运行，不依赖外部云主机常开。
- **耗时、资源需求与取消行为**：
  - GPU 环境（RTX 4060，峰值显存 `< 2.2 GB`）：`N007` 单句匿名化约 `0.22–0.5 s`（开启声纹/Whisper/绘图分析共约 `2–4 s`）。`A037` 单 400 ms 窗口推理仅 `3.7–6.0 ms`（开启 OpenVoice V2 克隆测试共约 `1.5–3 s`）。
  - 纯 CPU 环境（4–8 核，内存建议 `8 GB` 以上）：`N007` 关闭分析时单句约 `8–15 s`（开启分析约 `25–50 s`）。`A037` 单窗保护约 `49–57 ms`（开启克隆验证共约 `12–25 s`）。
  - 前端点击取消会中断浏览器 HTTP 等待连接，服务端当前正在执行的单句前向推理完成后会自动释放锁并在超出队列上限时自动清理临时目录。
- **已知限制**：
  1. `N007` 为说话人匿名化方法，输出会改变原说话人音色。其 DP-Pitch 模式因经过传统声码器 PyWORLD 基频重合成，会带来约 `3.5–4.0` 个百分点的额外词错误率增量。
  2. `A037` 在严格黑盒条件下对离散残差矢量量化模型（NaturalSpeech 3 + Opus 16k，攻击成功率 `41.7%`）的抑制难度高于连续谱克隆模型（OpenVoice V2 + Opus 16k，`8.3%`）。免注册通用模型（`v2_universal`）的抗克隆强度仍弱于 42 秒单说话人微调模型（`v2_mech_ac`）。

## 9. 附加文档

- 本分支平台说明文档：
  - [平台使用说明](docs/使用说明.md)
  - [算法接入规范](docs/算法接入规范.md)
  - [算法提交指南](docs/算法提交指南.md)
  - [接入自查清单](docs/接入自查清单.md)
- 本组独立算法源码与实验仓库文档：
  - [N007 DP-VOXLET 独立源码仓库 README](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/blob/bc0b966c73d7577c4cfb6b068b065fb25b7c6151/README.md)
  - [A037 VSMask 独立源码仓库 README](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/blob/26b489abb25d2b3501ed1ffbabfb2f1e4dd7e874/README.md)
