# 第N016组：说话人匿名化复现

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 N016 组 |
| 选题名称 | 说话人匿名化复现（SPSC 2022） |
| 成员 | 余果（评测与实验）；陈秦霖（论文与优化）；欧阳金霖（算法与部署） |
| GitHub 用户名 | chenqinlincd（本组提交账号） |
| 方法 ID | `group_n016_speaker_anonymization` |
| 本组仓库与提交分支 | https://github.com/chenqinlincd/algorithm_research_frontend/tree/group_n016_submission |

本组复现 SPSC 2022 论文《Speaker Anonymization by Pitch Shifting Based on Time-Scale Modification》。方法无需训练，对上传语音逐句随机移调：先重采样改变音高，再用时标修改（TD-PSOLA / PV-TSM 等）把时长恢复为原长，以削弱自动说话人验证（ASV）对身份的匹配，同时尽量保留内容可懂度。本组同时实现了论文方法、两个对照（WSOLA、PVLock）、本地评测与 Web 演示。

## 2. 论文与代码来源

- 论文名称、作者、年份与链接：Candy Olivia Mawalim, Shogo Okada, Masashi Unoki. *Speaker Anonymization by Pitch Shifting Based on Time-Scale Modification.* SPSC 2022: 35–42. DOI: 10.21437/SPSC.2022-7. https://www.isca-archive.org/spsc_2022/mawalim22_spsc.html
- 使用的 baseline / 开源项目及版本：论文 3.2.1 的 TD-PSOLA 与 3.2.2 的 PV-TSM；MATLAB 端使用 TSM Toolbox 2.03（`pvTSM` / `wsolaTSM`，许可证 `tools/TSM/LICENSE`）。TD-PSOLA 用 Praat 的 PSOLA（Python `parselmouth`）实现。无外部项目的预训练模型被用作匿名化方法；评测用的 ECAPA-TDNN / Whisper / 自训 Kaldi x-vector 见第 5 节。
- 本组算法代码位置或源码仓库及版本：https://github.com/Olivia498/voice_gogogo/tree/4f6b7b912eb7afe4f1af74302fe981140457bda9 （对应 `main` 提交 `4f6b7b9`，包含本次新增的平台适配接口）
- 第三方许可证与引用说明：TSM Toolbox 2.03 的原许可文件保留在 `tools/TSM/LICENSE`；论文、VPC 指标与原论文的引用已在项目报告中给出。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| PV-TSM（论文 3.2.2，相位声码器） | 已完成 | `src/dsp.py` + `src/anonymize.py`；Web 上传/样例可直接调用 |
| TD-PSOLA（论文 3.2.1，时域） | 已完成 | `src/td_psola.py`（Praat/parselmouth） |
| WSOLA 对照 | 已完成 | `src/dsp.py`；与论文方法同流程 |
| PVLock（PV-TSM + 相位锁定）对照 | 已完成 | `src/dsp.py`（相位锁定开关） |
| 本地评测：EER / WER | 已完成 | Kaldi M3 x-vector + Vosk；另有 ECAPA-TDNN + Whisper 辅助链路 |
| 六组控制实验 | 已完成 | LibriSpeech 40 句；见项目报告与 PPT |
| Web 演示与华为云部署 | 已完成 | FastAPI（`web/server.py`）+ 静态前端，公网 http://120.46.212.205:8000 |
| 评测平台适配接口 `/api/platform/anonymize` | 本次提交新增 | `web/server.py`；按平台的 `audio + method_id + parameters → artifacts` 规范 |

本组没有对论文方法做新的算法改动；新增内容主要是两个对照、评测、六组控制实验与 Web/云部署。已知限制见第 8 节。

## 4. 输入、输出与参数

输入：

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频：`audio/wav`、`audio/x-wav`、`audio/mpeg`、`audio/flac` | 是 | 单文件 ≤ 25 MB；服务端统一解码为 16 kHz 单声道 |

参数：

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `method` | select | 默认 `pv-tsm`；可选 `pv-tsm`、`td-psola`、`pvlock`、`wsola` | 选择匿名化方法或对照 |
| `span` | select | 默认 `23`；可选 `23`（2–3 半音）、`35`（3–5 半音） | 逐句随机抽取的半音档位 |
| `direction` | select | 默认 `both`；可选 `both`（升/降随机，论文式 1）、`up`（仅升调） | 移调方向 |
| `seed` | integer（可选） | 0–4294967295；样例用 `1` | 固定随机种子，便于复现；span=35、direction=up、seed=1 时抽到 +4 半音 |

输出：

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名后语音 | WAV | 本次输入经所选方法处理后的语音 |
| 原声/匿名对比图 | PNG | 波形对比，标题中含本次半音数 |
| 处理报告 | JSON | 方法、半音数、α、时长、耗时 |

## 5. 环境与安装

- 已验证系统：Windows 11 + Oracle VirtualBox 7.2.22 的 Ubuntu 24.04 LTS（评测）；线上服务为 Linux（华为云）CPU。
- 主要依赖：Python 3.12、FastAPI、NumPy、soundfile、parselmouth 等，见 `requirements.txt` 和锁定的 `requirements.lock`；另有 MATLAB R2024b + TSM Toolbox 2.03 的论文原版复现脚本（`tools/matlab/`）。
- CPU：评测虚拟机 4 vCPU / 8 GiB；不需要 GPU。
- 依赖文件：https://github.com/Olivia498/voice_gogogo/tree/4f6b7b912eb7afe4f1af74302fe981140457bda9/requirements.txt
- 权重（约 226 MB）下载（GitHub Release）：https://github.com/Olivia498/voice_gogogo/releases/download/v1.0-weights/models.zip （解压到 `models/`：`ecapa/` 与 `whisper-base.en/`），或运行 `python scripts/fetch_models.py`。
- 百度网盘备份（文件夹 `N016-说话人匿名化权重`）：https://pan.baidu.com/s/1RFxxnLqwI1W_z6DocumT9g?pwd=str3 提取码：`str3`（内含 `models.zip`，约 217 MB）。

安装命令（在 `voice_gogogo` 根目录）：

```bash
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -r requirements.lock
# Linux/macOS: .venv/bin/python -m pip install -r requirements.lock
python scripts/fetch_models.py
```

## 6. 启动与运行

**平台前端：**

```bash
git clone https://github.com/chenqinlincd/algorithm_research_frontend.git
cd algorithm_research_frontend
git switch group_n016_submission
npm install
npm run dev
```

打开终端输出的地址 → “方法集合” → 找“说话人匿名化复现：基于时标修改的随机移调”（方法 ID `group_n016_speaker_anonymization`）→ 详情页点样例/上传音频 → 选择参数 → “开始处理” → 预览/下载结果。

算法配置文件：`public/methods/group_n016_speaker_anonymization.json`。

**算法服务：**

```bash
git clone https://github.com/Olivia498/voice_gogogo.git
cd voice_gogogo
python web/server.py --host 0.0.0.0 --port 8000
```

线上服务：http://120.46.212.205:8000 （平台适配接口 `POST /api/platform/anonymize` 已上线，实测可用）。

**第一次运行（样例）：** 目标方法选 `pv-tsm`，`span=35`，`direction=up`，`seed=1`，上传 `public/samples/group_n016_speaker_anonymization/p257_009.wav`。本次抽到 +4 半音；处理后返回匿名 wav、波形对比图与 JSON 报告；可在结果卡片预览/下载。换 `method=pvlock`，同参数可对比可懂度的恢复。

**结果与清理：** 服务输出在 `voice_gogogo/outputs/web/`，文件名形如 `<job>_plat_anon.wav` / `_plat_cmp.png` / `_plat_report.json`；清理时删除该目录中本次生成的文件即可（不会删除 `models/`）。

## 7. 样例与实际结果

样例都由同一条输入 `p257_009.wav` 在 n=+4 半音下产生，参数：`span=35`、`direction=up`、`seed=1`。

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| PV-TSM | [p257_009.wav](public/samples/group_n016_speaker_anonymization/p257_009.wav) | [p257_009_pv-tsm.wav](public/samples/group_n016_speaker_anonymization/p257_009_pv-tsm.wav) | method=pv-tsm | 默认 phaseLocking=0 时 Vosk 转写明显偏离原句（可懂度下降） |
| PVLock | 同上 | [p257_009_pvlock.wav](public/samples/group_n016_speaker_anonymization/p257_009_pvlock.wav) | method=pvlock | 开启相位锁定后 Vosk 转写恢复为原句 |
| TD-PSOLA | 同上 | [p257_009_td-psola.wav](public/samples/group_n016_speaker_anonymization/p257_009_td-psola.wav) | method=td-psola | 转写仍正确，但 o-a EER 约等于原声（隐私很弱） |

另外附带 WSOLA 对照输出：`public/samples/group_n016_speaker_anonymization/p257_009_wsola.wav`。

## 8. 验证与已知限制

- 实际执行过的测试：`pnpm run test`（等价 npm test）6/6 通过，`pnpm run build` 成功（1589 modules）；平台 contract 的 `validateManifest` / 默认参数校验通过；`python -m py_compile web/server.py` 通过。样例指标见项目报告（VCTK 480 句 / 40 说话人；LibriSpeech 40 句控制实验）。
- 接口当前是否可用：在线演示 http://120.46.212.205:8000 可访问；`/api/platform/anonymize` 已上线并完成端到端验证：用 p257_009.wav、method=pv-tsm、span=35、direction=up、seed=1 的 multipart 请求返回 200（message：“匿名化完成：PV-TSM，+4 半音”），artifacts 3 个（匿名 wav、对比 png、json 报告），下载均 200 且 CORS 为 `*`。
- 已知问题 / 尚未完成：自训 x-vector 的绝对 EER 不能与论文对齐（只比排序）；未完整复现 VPC 2022 半知情攻击；仅验证相位锁定这一个开关，未提出新的相位约束算法；VCTK 只用了 40 位说话人 480 句，置信区间尚未做；未做人工听测。
- 耗时、资源与取消：纯 CPU；单句约几秒（取决于长度与 CPU）。接口是同步请求，无异步任务 ID；前端取消等待不会停止已开始的请求，已生成文件会留在 `outputs/web/`，需按上面的方法手工清理。

## 9. 附加文档

- [本组源码仓库 README 与完整运行说明](https://github.com/Olivia498/voice_gogogo/blob/4f6b7b912eb7afe4f1af74302fe981140457bda9/README.md)
- [在线演示](http://120.46.212.205:8000)
- [论文原文（ISCA Archive）](https://www.isca-archive.org/spsc_2022/mawalim22_spsc.html)
- [平台算法接入规范（上游）](https://github.com/lym-lab/algorithm_research_frontend/blob/main/docs/算法接入规范.md)

除上述链接外无其他附加文档；复现结果说明见源码仓库 README 的“离线测评”一节。
