# A095 网页展示与算法身份审计

> 归档说明：本审计记录 2026-11-27 时的页面与样例状态（当时样例为 4 秒男声，CAM++ 约 0.276）。
> 2026-12-22 展示样例已替换为 LibriSpeech dev-clean 女声（4.005 s，CC BY 4.0），当前样例数值为
> CAM++ 0.129394、输出 7.129 s（job `9d02acef0b67`）；文中 `platform/frontend/...` 路径对应
> fork 仓库根目录的 `public/...`。

- 审计日期：2026-11-27
- 对象：课程平台方法页、FastAPI 服务文案、方法 JSON、样例与结果指标
- 结论：身份与结论表述基本准确；2026-11-27 修正了两处“所有预设都叫 Smooth-21”
  的展示问题。修正只改文案，不改算法、权重或历史结果。

## 1. 页面身份

| 展示项 | 当前内容 | 判定 |
| --- | --- | --- |
| 方法名称 | “A095 语音匿名化（Projected CFG）” | 准确，未冒充 MaskNet/A045 |
| 英文名 | “Training-Free Voice Anonymization with Projected CFG” | 与论文方法一致 |
| 分类 | 主动防御 | 与课程平台分类一致 |
| 摘要 | “默认使用官方 Smooth-21 Projected CFG……可切换 Global/Token 投影” | 准确（2026-11-27 修正） |
| 方法说明 | 论文名、官方代码链接、Seed-VC V2 两阶段、免训练、固定 AR、1–5 秒、约 6 分钟、CAM++ 局限 | 准确，未声称训练或完全复现论文数值 |
| 参数 | 预设 `smooth21/smooth/global/token`、30 步、两个可选 CFG 系数 | 与官方预设一致 |
| 样例 | 4 秒男声真实 Smooth-21 推理，CAM++ 约 0.276，输出可能更长 | 真实单样本结果，未作为总体性能 |
| 运行时 | CPU 单任务顺序处理 | 准确 |

## 2. 权重与算法身份

| 项 | 事实 | 证据 |
| --- | --- | --- |
| 算法 | 官方 Seed-VC V2 + A095 Projected CFG | 官方 `inference_v2.py`、`modules/v2/`、`run.sh` |
| 权重 | 官方公开预训练权重，未修改 | `work/evidence/delivery/weights-inventory.txt`、`reproduction/source_sha256.txt` |
| 本项目改动 | CPU 精度/诊断开关、服务封装、实验框架 | `reproduction/cpu_patches.diff`、`platform/service/app/` |
| 训练 | 无训练、无微调 | 全部代码与证据 |
| 网页是否展示权重哈希 | 否 | 页面只展示方法说明；哈希在证据包中 |

页面没有把独立实验分支标成官方方法，也没有把 CPU 封装说成作者官方部署。
但页面本身不展示权重清单或哈希，评阅时需结合 `weights-inventory.txt` 与
`config-snapshot/service-source*.sha256`。

## 3. 结果与样例表述

| 展示项 | 内容 | 判定 |
| --- | --- | --- |
| 样例 CAM++ 0.276 | 离线女性 AR 复现（6.56 秒） | 真实；不是服务 job 的数值 |
| 服务 E2E 0.324 | job `f998d8bf7543`（5.074 秒） | 真实；与样例差异来自随机种子，不是回归 |
| 页面总体结论 | 未展示“隐私稳健提升”“论文数值完全复现”等 | 准确，未夸大 |
| 正式实验结论 | 仅在报告/证据中出现，含 ECAPA 不复现、WER 略差、投影项无增益等负面结果 | 准确，未被页面营销化 |

样例与正式 30 条实验不是同一批音频，不能把 0.276/0.324 当作方法总体效果。
页面文案已注明“CAM++ 只是客观说话人相似度，不等同于主观匿名性”。

## 4. 2026-11-27 展示修正

修正前：

- `platform/service/app/main.py` 的成功消息固定为
  “A095 Smooth-21 Projected CFG 真实 CPU 推理完成”，即使用户选择
  `global`/`token`/`smooth`；
- `platform/service/app/metrics.py` 的 `paper.implementation` 固定写
  “官方 Smooth-21 Projected CFG 预设”；
- 方法 JSON 摘要写“使用官方 Smooth-21 Projected CFG”，未说明可切换预设。

修正后：

- 成功消息按 `projection_preset` 显示实际预设（Smooth-21 / Smooth / Global / Token）；
  Smooth-21 的文案与历史 E2E `work/evidence/delivery/ar-fix/e2e-console.txt`
  逐字一致；
- `metrics.json` 的 `implementation` 改为通用“官方 A095 Projected CFG”，
  具体预设由 `effective_config` 记录；
- 方法 JSON 摘要/说明注明“默认 Smooth-21，可切换 Global/Token”。

| 文件 | 修正前 sha256 | 修正后 sha256 |
| --- | --- | --- |
| `platform/service/app/main.py` | `69c0a75755f1367aa1cc33f7d337707685830436fcd595a2821c7c7434e5a225` | `3150e549fdb860452023890938f0cee428f0ef228347f6307e21e469161c7202` |
| `platform/service/app/metrics.py` | `cecab1fc6dc06811e5ff2277e427c5fcde1f1b17223b0b1307829c6dfcd6c787` | `9d03207254f9353f3ad7fb2472d6452cbfc46ce4ead4decb561c52ec6ea39ef3` |
| `platform/frontend/public/methods/a095_voice_anonymization.json` | `7d9f1276f9715e5937be5f4b0e890b1319b30a9cd82bd82da99571303300f3ad` | `f4fe35a70a1279f29bdaf636b0a76c2962bab6e21dd00f7d17351b6a75d758e9` |
| `platform/frontend/dist/methods/a095_voice_anonymization.json` | 同上（构建产物） | 同上（已重新构建） |

影响范围：

- 不改推理、参数语义、权重或历史结果；
- `smooth21` 请求的返回消息不变，历史 E2E 与样例仍有效；
- 前端已重新 `npm run build`，`dist/` 与 `public/` 方法 JSON、样例逐字节一致；
- 平台测试 6/6 通过；
- 旧的服务源码快照保留为 `config-snapshot/service-source.sha256`，新快照为
  `config-snapshot/service-source-20261127.sha256`。

## 5. 仍需人工确认的项目

1. 浏览器方法页的实际排版与文案（自动化未做点击截图）；
2. 样例播放与试听；
3. 自备音频真实推理、结果下载与错误提示；
4. 生产部署时的方法 JSON endpoint 与 CORS 是否指向正确域名；
5. 若修改方法 JSON 或 endpoint，是否重新构建 `dist/`。

以上步骤见 `BROWSER_ACCEPTANCE.md`。

## 6. 非声明

- 本项目不是作者官方部署，也不代表作者对方法的背书；
- 不声称复现论文全部数值；
- 不声称 A095 在正式实验中取得稳健隐私提升；
- 不把独立削波控制、2×2 消融或平台服务说成论文官方组件；
- 不把样例单条 CAM++ 当作总体匿名性结论。