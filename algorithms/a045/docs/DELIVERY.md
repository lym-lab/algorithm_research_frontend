# A045 最终交付与队友集成清单

- 日期：2026-11-27（2026-12-16 复核更新）
- 项目根：`algorithms/a045`
- 前端：`<本仓库根目录>`
- 状态：**代码、文档、证据与负结果已封存；2026-12-16 复核与自动化验收通过（校验和全过、五方法真实闭环 0 失败、只读预检 51/53）；浏览器逐项人工验收仍为 PENDING；未 push、未创建 PR、未做小组最终提交，等待小组统一提交。**

---

## 1. 一句话交付说明

本项目交付的是论文的“机制复现 + 缩小版基础实验 + 诊断与创新 pilot”：官方 AudioSeal 与 PerTh 推理、历史 `MaskNet_AT_P` 诊断、本项目独立实现的 PA-TFM、30 条正式实验、阈值迁移 pilot、GN20 确认实验，以及 `MaskNet(A,P)` 独立重实现的 Phase 0/1/1b 负结果。**不是论文全量数值复现，不包含作者官方 MaskNet。**

---

## 2. 交付物地图

### 2.1 建议直接纳入小组仓库的文本与代码（体积小）

| 路径 | 内容 | 体积 | 说明 |
|---|---|---:|---|
| `README.md` | 项目总览、状态、复现命令、限制 | 24 KB | 入口 |
| `PROGRESS.md` | 唯一进度真相源、阶段判定、提交记录 | 60 KB | 必须保留 |
| `DEPLOYMENT.md` | 回环部署、SSH 隧道、TLS/反代方案 | 12 KB | 未公网部署 |
| `BROWSER_ACCEPTANCE.md` | 浏览器人工验收步骤与已知问题 | 8 KB | 用户执行 |
| `docs/PERSONAL_MODULE_REPORT.md` | 个人模块报告（最终交付版） | 40 KB | 评分主文档 |
| `docs/DELIVERY.md` | 本文件 | 8 KB | 集成清单 |
| `docs/INTERFACE.md` | 五方法服务接口契约 | 12 KB | 前后端联调 |
| `docs/INNOVATION_EVIDENCE.md` | 创新评分证据表 | 12 KB | 评分证据 |
| `docs/METHOD_DISPLAY_AUDIT.md` | 网页方法名/权重来源/身份审计 | 8 KB | 防止误标 |
| `docs/bench/*.md` | 方法身份、诊断、正式实验、pilot、GN20、MaskNet 协议/报告/研究章节 | 376 KB | 全部保留 |
| `backend/` | FastAPI 服务（5 方法、校验、产物管理） | 128 KB | 可直接运行 |
| `scripts/bench/` | runner、分析器、诊断、MaskNet 训练/分析 | 1.1 MB | 可复现 |
| `tests/` | 契约测试、MaskNet 合同测试等 | 180 KB | 无权重测试可先跑 |
| `masknet_ap/` | 独立路由器、损失、Phase 1b 模块 | 148 KB | 训练代码 |
| `configs/`（实际路径 `masknet_ap/configs/`） | Phase 1/1b 配置 | 12 KB | 与证据对应 |
| `constraints-cpu.txt` | CPU wheel 索引与依赖约束 | 4 KB | 防 CUDA wheel 顶替 |
| `evidence/bench/method_identity.json` | 方法身份证据 | 20 KB | 身份核验 |
| `evidence/bench/checksums.sha256` | 全局校验清单 | 40 KB | 覆盖全部可交付文本与校验文件 |

### 2.2 建议作为“轻量证据”纳入

| 路径 | 内容 | 体积 | 说明 |
|---|---|---:|---|
| `evidence/bench/formal30_analysis/` | summary、7 表、10 图、图哈希 | 2.2 MB | 正式实验结果的可读证据 |
| `evidence/bench/calibration_pilot_analysis/` | pilot 表、图、假设检验 | 368 KB | 创新 pilot 证据 |
| `evidence/bench/gn20_confirmation/` | 审计、冻结阈值、指标、案例、5 图、520 条记录 | 5.0 MB | 确认实验完整证据（不含大音频） |
| `evidence/bench/masknet_phase01/` | 检查、400 步日志、checkpoint、968 条评测、10 图 | 3.8 MB | 负结果证据 |
| `evidence/bench/masknet_phase1b/` | 封存、梯度诊断、扫描、5 变体、筛选、10 图 | 9.7 MB | 负结果证据 |
| `evidence/bench/masknet_final_seal/` | 阶段 11 + Phase 1b 最终封存包与 SHA-256 清单 | 见目录内 README | 封存证据 |
| `evidence/bench/diagnostics/` | A_T / PA-TFM 诊断 JSON、日志、摘要 | 1.3 MB | 诊断证据 |
| `evidence/acceptance_20261216/` | 2026-12-16 五方法闭环与只读预检原始 JSON、`checksums.sha256` | 60 KB | 自动化验收证据 |

### 2.3 不要直接入库（体积大 / 可从 runner 重建 / 受限）

| 路径 | 体积 | 原因 | 替代做法 |
|---|---:|---|---|
| `weights/` | 268 MB | 作者权重与转换权重，不入库 | 按 `AUDIT.md` 的 SHA-256 与来源重新放置 |
| `data/raw/` | 244 MB | LibriSpeech 原始音频，许可证允许但不重分发 | 用 `data/manifests` + 公开下载说明重建 |
| `evidence/bench/formal30/` 的 1,440 个 WAV | 749 MB | 可由 runner 以相同配置重跑 | 只交付 `config.json`、`run.json`、`metrics.csv`、`checksums.sha256`、`run.log`；音频留在 ECS |
| `outputs/` | 1.6 MB | 服务产物，TTL 自动清理 | 不入库 |
| `.venv/` | 数 GB | 环境 | 按 README §4 重建 |

> 课程仓库若限制体积：优先保留 2.1 + 2.2 的文本/图/表；`formal30` 的原始 WAV 以“服务器留存 + 校验和可复核”方式交付，并在 README 中写明重跑命令。

---

## 3. 队友集成步骤

1. **复制文本与代码**：按 2.1、2.2 复制到小组仓库同一相对路径；保持 `docs/`、`scripts/bench/`、`backend/` 的相对结构。
2. **前端单独集成**：`<本仓库根目录>` 的 `public/methods/*.json`、页面组件与 `package.json` 按小组前端规范合并；本仓库不复制 `node_modules` 与 `dist`。
3. **权重放置**（不提交）：
   - `weights/converted/generator_base.restricted.pt`
   - `weights/converted/detector_base.restricted.pt`
   - `weights/generator.pt`、`weights/detector.pt`、`weights/masknet.pt`
   - 来源、SHA-256 与转换脚本见 `AUDIT.md`、`scripts/convert_base_checkpoints.py`、`scripts/verify_converted_equivalence.py`。
4. **数据放置**（不提交）：按 `data/manifests` 与 `docs/bench/EXPERIMENT_GUIDE.md` 准备 LibriSpeech dev-clean；正式 run 的说话人与话语清单已固定在 `evidence/bench/formal30/config.json`。
5. **环境**：`python3 -m venv .venv` 后按 `README.md` §4 安装；只在 A045 venv 内操作，不影响 A095。
6. **校验**：先跑 `sha256sum -c evidence/bench/checksums.sha256`；若复制时缺少大文件，按清单中的“可重建”项处理，不要把缺失项伪造成通过。
7. **启动与验收**：按 `docs/INTERFACE.md` §1 启动后端与前端，按 `BROWSER_ACCEPTANCE.md` 逐项人工验收。
8. **提交**：由小组统一 fork/PR；本项目未 push、未创建 PR。提交前核对 `git status`，不要带权重、音频、`.venv`、`outputs/`。

---

## 4. 启动命令

```bash
# 后端（仅回环）
cd algorithms/a045
.venv/bin/python -m backend --host 127.0.0.1 --port 8100 --log-level warning

# 前端预览
cd <本仓库根目录>
npm run build
npm run preview -- --host 127.0.0.1 --port 4173

# SSH 隧道（在本地机器执行）
ssh -N -L 4173:127.0.0.1:4173 -L 8100:127.0.0.1:8100 root@<ECS 地址>
```

健康检查：

```bash
curl -s http://127.0.0.1:8100/healthz
```

期望 `status=ok`、`pipeline_mode=real`、`methods` 含五个 ID。

---

## 5. 证据校验

```bash
cd algorithms/a045
sha256sum -c evidence/bench/checksums.sha256

# MaskNet 封存
cd evidence/bench/masknet_phase01 && sha256sum -c checksums.sha256
cd ../masknet_phase1b && sha256sum -c checksums.sha256
cd ../masknet_final_seal && sha256sum -c checksums.sha256

# 2026-12-16 验收证据
cd algorithms/a045/evidence/acceptance_20261216
sha256sum -c checksums.sha256
```

- `evidence/bench/checksums.sha256` 覆盖 289 项可交付文本、脚本、数据清单、文档与各 run 的校验文件（2026-12-16 仅刷新被修订文档的哈希，条目数不变）；
- 阶段 11 封存包：`evidence/bench/masknet_phase1b/archive/phase01_evidence.tar.gz`，SHA-256 `95e68d6487008b838895487dd946d4d872b1de75fe7ef9080bd3f72af6f30eb8`；
- `evidence/bench/masknet_phase1b/archive/phase01_files.sha256` 为该包内 27 个文件的清单；
- 阶段 11 + Phase 1b 最终封存：`evidence/bench/masknet_final_seal/`，145 个文件、14,009,612 B；tarball SHA-256 `b0b64df0be1e7d8429a7f70463864686bf0cbfcfad309091d74bb78ed7f4f6fc`；从仓库根执行 `sha256sum -c evidence/bench/masknet_final_seal/files.sha256`，再在封存目录执行 `sha256sum -c checksums.sha256`；
- 任何 `FAILED` 都必须如实报告，不得删除清单项或改写历史结果。

---

## 6. 浏览器人工验收

按 `BROWSER_ACCEPTANCE.md` 执行，至少覆盖：

1. 五个方法页均可打开，方法名与身份说明正确；
2. 上传 WAV 后能返回音频与 JSON 两个产物；
3. 音频可播放、可下载；JSON 可打开且包含 `scores.controls` 四列；
4. 错误路径：非 WAV、过短、超长、未知方法至少各触发一次；
5. 页面明确标注演示样例为合成信号；
6. 不把 `masknet_at_p` 显示为作者官方 MaskNet，不把 `patfm` 显示为论文数值复现。

验收完成后，在 `BROWSER_ACCEPTANCE.md` 记录日期、操作人、PASS/FAIL 与截图/日志路径。

---

## 7. 方法身份速查

| 平台 ID | 身份 | 结论 |
|---|---|---|
| `audio_seal` | Web：历史 step-600 适配 AudioSeal（A_T）；离线 `A`：官方基座 AudioSeal | Web 只称“适配 AudioSeal（A_T）”；A_T 的 payload 已确认失效，仅 presence 诊断；官方 `A` 仅在离线基准单独报告 |
| `perth` | PerTh + decoder confidence | proxy 分数，不是独立检测器 |
| `parallel_ap` | Web：`x + δ_A_T + δ_P`；离线 `Parallel_A_P`：`x + δ_A + δ_P` | 直接并联基线（α=1），不是论文自适应路由 |
| `masknet_at_p` | 历史 `v0.2.0-latent600` 路由 | 近恒等，**不是论文 MaskNet** |
| `patfm` | 本项目 Eq.4 独立实现 | 默认检测失败，**不是论文 PA-TFM 数值** |
| （离线）独立 MaskNet | 本项目 11,090 参数路由器 | Phase 1b 负结果，**不是作者官方方法** |

---

## 8. 已知限制与不可声称

1. 数据、攻击、系统数量均缩小，不是论文全量复现；
2. 无 1% FPR 结论；GN20 确认实验的 TPR 提升伴随 FPR 上升；
3. A_T payload 失效，只能 presence 诊断；
4. PA-TFM 默认配置检测失败；
5. MaskNet 独立重实现未通过 S1–S6，`det_norm` 仅差 S3，不得写成通过；
6. Phase 2 未启动，训练数据 0.5416 h 远低于论文约 100 h；
7. 浏览器逐项人工验收未完成（2026-12-16 自动化闭环已通过：五方法真实推理、2 产物、四列对照、失败路径与重放均通过；人工点击与试听仍待用户，见 `BROWSER_ACCEPTANCE.md` §10）；
8. 未 push、未创建 PR、未做小组最终提交。

---

## 9. 最终提交状态

- 代码与证据：已封存于本机与 ECS；
- 远程仓库：未 push；
- Pull Request：未创建；
- 小组最终提交：等待用户与小组统一执行；
- 任何公网部署、权重修改、Phase 2/3 重启均需新的明确批准。