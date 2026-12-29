# DiffAnon 可控语音匿名化（暂定 A019）

> 本项目由把徐望独立完成。A019 为暂定编号，尚未得到课程方确认。

本项目复现论文 **DiffAnon: Diffusion-based Prosody Control for Voice Anonymization**，并在统一的条件扩散框架上实现音素/词级层级控制、韵律身份泄露归因和长对话跨话轮匿名化。平台页面支持上传 WAV、调整韵律引导与 DDIM 步数、试听并下载匿名化结果和本次处理报告。

## 1. 小组与项目

| 信息 | 本组内容 |
| --- | --- |
| 组号 | A019（暂定） |
| 选题名称 | DiffAnon：基于扩散韵律控制的语音匿名化复现与扩展 |
| 成员与分工 | 把徐望（@miTSuri-26）：独立完成全部工作，包括论文复现、算法扩展、接口开发、前端接入、实验验证与文档撰写。 |
| 方法 ID | `group_019_diffanon` |
| 本组仓库与提交分支 | `https://github.com/miTSuri-26/algorithm_research_frontend/tree/group_019_submission` |

目标是在尽量保持语义和表达性韵律的同时，将源说话人身份替换为稳定伪身份；扩展模块进一步处理词内/跨词控制、高风险韵律定位以及长对话中的话轮时序习惯。

## 2. 论文与代码来源

- 论文：[DiffAnon: Diffusion-based Prosody Control for Voice Anonymization](https://arxiv.org/abs/2604.26281)，arXiv:2604.26281v2。
- 作者代码：[rsmlgen/diffanon](https://github.com/rsmlgen/diffanon)。
- 本组源码：[algorithms/group_019_diffanon](algorithms/group_019_diffanon)。
- 本组独立实现使用 MIT License，详见[许可证](algorithms/group_019_diffanon/LICENSE)、[NOTICE](algorithms/group_019_diffanon/NOTICE)和[引用信息](algorithms/group_019_diffanon/CITATION.cff)。
- 课程平台前端及论文、作者代码分别遵循其自身许可；本组没有将外部语音数据写入仓库。

## 3. 本组实现内容

| 功能 | 状态 | 实现与验证入口 |
| --- | --- | --- |
| DiffAnon 主链路复现 | 已完成 | `diffanon/codec.py`、`mpm.py`、`speaker.py`、`model.py`；基础 WAV 样例和 `synthetic_metrics.json` |
| 音素/词级层级解耦 | 已完成机制验证 | `diffanon/alignment.py`、双路 CFG 与 `examples/hierarchy` |
| 韵律泄露归因与门控 | 已完成机制验证 | `diffanon/leakage.py`、归因脚本、`examples/leakage` |
| 长音频与对话匿名化 | 已完成机制验证 | `diffanon/dialogue.py`、对话脚本、`examples/dialogue` |
| 平台 HTTP 接入 | 已完成 | `server.py` 提供 `/health`、`/process`、`/files/...`，返回 WAV 与 JSON |
| 前端方法页面 | 已完成 | [方法 JSON](public/methods/group_019_diffanon.json)及三组真实输入输出样例 |

核心复现包括训练式 RVQ waveform codec、Q1 语义条件、Q1:8 扩散目标、log-F0/能量/V-UV 韵律条件、伪说话人池、条件 DDPM、确定性 DDIM 和 classifier-free guidance。详细设计与实验过程见[项目报告](docs/group_019_diffanon/PROJECT_REPORT.md)。

## 4. 输入、参数与输出

| 输入字段 | 类型 | 必填 | 限制 |
| --- | --- | --- | --- |
| `audio` | WAV 音频，`audio/wav` | 是 | 最大 25 MB；服务端再次检查 RIFF/WAVE 文件头 |

| 参数 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `prosody_guidance` | number | 0.5，范围 0–2 | 控制源韵律注入强度 |
| `steps` | integer | 32，范围 4–100 | DDIM 采样步数 |
| `seed` | integer | 23，范围 0–2147483647 | 控制伪身份选择和生成噪声 |

| 输出 | 类型 | 含义 |
| --- | --- | --- |
| `diffanon_anonymous.wav` | WAV | 本次输入实际生成的匿名语音 |
| `diffanon_report.json` | JSON | 参数、模型版本、耗时、输出时长和任务标识 |

HTTP 协议符合平台规范：`POST multipart/form-data`，文件字段为 `audio`，同时包含 `method_id` 和 JSON 字符串 `parameters`。输出保存一小时后由服务按任务目录清理，可通过 `DIFFANON_OUTPUT_TTL_SECONDS` 调整。

## 5. 环境与安装

已验证目标环境：Node.js 22 或更新 LTS、Python 3.10–3.12、PyTorch 2.1 或更新。合成模型可以在 CPU 上演示，CUDA 可显著缩短生成时间。仓库不提交模型权重；五个课程模型文件由清单记录 SHA-256，可从独立 DiffAnon 仓库或 GitHub Release 准备。

克隆本组 Fork 并安装前端：

```bash
git clone https://github.com/miTSuri-26/algorithm_research_frontend.git
cd algorithm_research_frontend
git switch group_019_submission
npm install
```

安装算法服务：

```bash
cd algorithms/group_019_diffanon
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[service,dev]"
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[service,dev]"
```

从本地独立项目复制并校验模型：

```bash
python prepare_models.py --source /path/to/DiffAnon-Extended/synthetic_demo
python prepare_models.py --check
```

也可以在发布模型资产后从 GitHub Release 下载：

```bash
python prepare_models.py --base-url https://github.com/miTSuri-26/DiffAnon-Extended/releases/download/v1.0.0
```

模型放在被 Git 忽略的 `algorithms/group_019_diffanon/models/base/`，不会进入成果 PR。

## 6. 启动与第一次处理

终端 1，在算法目录和已激活的 Python 环境中启动服务：

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

浏览器访问 <http://127.0.0.1:8000/health>，确认 `ready` 为 `true`。

终端 2，在仓库根目录启动前端：

```bash
npm run dev
```

打开终端显示的地址，进入“方法集合”，选择“DiffAnon 可控语音匿名化”。可以先点击基础样例，再上传自己的 WAV，使用默认参数 `prosody_guidance=0.5`、`steps=32`、`seed=23`，点击“开始处理”。完成后页面可直接试听并下载 WAV 和 JSON。

如果前端端口不是 5173，设置允许来源后重启服务：

```powershell
$env:DIFFANON_CORS_ORIGINS='http://127.0.0.1:5174'
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

可通过 `DIFFANON_DEVICE=cpu` 或 `DIFFANON_DEVICE=cuda` 固定推理设备。

## 7. 样例与实验结果

| 样例 | 输入 | 输出 | 参数/条件 | 观察重点 |
| --- | --- | --- | --- | --- |
| 基础匿名化 | [源语音](public/samples/group_019_diffanon/base_source.wav) | [匿名语音](public/samples/group_019_diffanon/base_anonymized.wav) | guidance 0.5，32 步，seed 23 | 内容保持与伪身份替换 |
| 泄露风险门控 | [源语音](public/samples/group_019_diffanon/leakage_source.wav) | [门控输出](public/samples/group_019_diffanon/leakage_anonymized.wav) | 积分梯度与软门控 | 高风险 F0/能量模式定向衰减 |
| 长对话匿名化 | [原对话](public/samples/group_019_diffanon/dialogue_source.wav) | [匿名对话](public/samples/group_019_diffanon/dialogue_anonymized.wav) | 4 说话人，8 话轮，17 分块 | 稳定伪身份与跨话轮时序重构 |

保存的诊断结果：基础合成说话人验证准确率 70.8%；层级双路条件的同噪声输出 RMS 差为 0.0181；泄露探针在合成留出集达到 100%，F0 level 是首要归因模式；长对话的说话人间话轮时长离散度由 0.16056 降至 0.04909，应答间隔离散度由 0.64470 降至 0。上述数字均为随附合成语料上的机制检查，不作为真实部署隐私保证。

## 8. 验证与已知限制

提交前在仓库根目录执行：

```bash
npm test
npm run verify:diffanon
npm run build
python -m compileall -q -x "(.venv|models|outputs)" algorithms/group_019_diffanon
python algorithms/group_019_diffanon/prepare_models.py --check
python -m pytest -q algorithms/group_019_diffanon/test_server_contract.py
```

仓库还提供 `python algorithms/group_019_diffanon/smoke_test.py`，安装 PyTorch 后可检查基础训练、采样和三项扩展接口。当前课程模型由合成语料训练，适合代码路径、控制变量和平台闭环演示；真实语音研究评测需另行配置正式语料、ASV/ASR 与主观听测。同步 HTTP 请求会持续到生成完成，前端取消后服务端子进程可能继续运行至当前推理结束。

## 9. 附加材料

- [源代码与算法运行说明](algorithms/group_019_diffanon/README.md)
- [完整 Markdown 项目报告](docs/group_019_diffanon/PROJECT_REPORT.md)
- [Word 项目报告](docs/group_019_diffanon/DiffAnon_项目报告.docx)
- [中文答辩 PPT](slides/DiffAnon_课程大作业答辩.pptx)
- [现场演示指南](docs/group_019_diffanon/DEMO_GUIDE.md)
- [音素/词级扩展说明](docs/group_019_diffanon/HIERARCHICAL_EXTENSION.md)
- [泄露归因扩展说明](docs/group_019_diffanon/LEAKAGE_ATTRIBUTION.md)
- [长对话扩展说明](docs/group_019_diffanon/DIALOGUE_EXTENSION.md)
- [合成实验说明](docs/group_019_diffanon/SYNTHETIC_EXPERIMENT.md)
- [PR 正文模板](docs/group_019_diffanon/PR_BODY_TEMPLATE.md)

## 10. 成果提交

提交分支为 `miTSuri-26:group_019_submission`，目标分支为 `lym-lab/algorithm_research_frontend:main`。后续更新沿用同一成果 PR。
