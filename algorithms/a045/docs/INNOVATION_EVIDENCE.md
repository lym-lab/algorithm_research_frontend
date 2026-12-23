# A045 创新成果评分证据表

- 日期：2026-11-27
- 项目：`algorithms/a045`
- 用途：课程最终交付时，为“基础完成度 + 创新加分”逐项提供可核验的证据路径、结论口径与不可声称边界。
- 原则：只列真实执行、可从原始文件复核的内容；负结果与失败记录同样计入证据，不把诊断分支写成成功复现。

---

## 0. 一次性核验命令

```bash
cd algorithms/a045

# 全局清单（文档、脚本、数据清单、各 run 的校验文件）
sha256sum -c evidence/bench/checksums.sha256

# 各实验目录的原始清单
cd evidence/bench/formal30 && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/formal30_analysis && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/calibration_pilot && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/calibration_pilot_analysis && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/gn20_confirmation && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/masknet_phase01 && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/masknet_phase1b && sha256sum -c checksums.sha256 && cd -
cd evidence/bench/masknet_final_seal && sha256sum -c checksums.sha256 && cd -

# 阶段 11 封存包
cd evidence/bench/masknet_phase1b && sha256sum -c archive/phase01_files.sha256 && cd -

# 记录数量与关键判定（只读）
python3 - <<'PY'
import json
p='evidence/bench/gn20_confirmation/metrics.json'
print('GN20:', json.load(open(p)).get('decision', 'see file'))
p='evidence/bench/masknet_phase1b/screening.json'
print('Phase1b any_pass:', json.load(open(p))['any_pass'])
PY
```

判定：所有 `sha256sum -c` 必须无 `FAILED`；`screening.json` 的 `any_pass` 必须为 `false`，与负结果一致。

---

## 1. 基础完成度

| 交付项 | 证据路径 | 核验方式 | 状态 |
|---|---|---|---|
| 论文与代码来源审计 | `README.md` §2、`AUDIT.md`、`docs/bench/METHOD_IDENTITY.md`、`evidence/bench/method_identity.json` | 文件内容 + 权重 SHA-256 | 完成 |
| 五方法身份核验 | `docs/bench/METHOD_IDENTITY.md`、`docs/METHOD_DISPLAY_AUDIT.md` | 与前端 `public/methods/*.json` 对照 | 完成 |
| 五方法 CPU 服务 | `backend/`、`docs/INTERFACE.md`、`tests/test_web_service*.py` | `python -m backend` + `GET /healthz` | 完成，浏览器逐项验收待用户 |
| 30 条正式实验 | `evidence/bench/formal30/`、`docs/bench/FORMAL30_REPORT.md` | 30/30 样本、1,440 条、`sha256sum -c` | 完成 |
| 分析与图表 | `evidence/bench/formal30_analysis/` | 7 表、10 图、summary + 校验和 | 完成 |
| 攻击与质量口径 | `docs/bench/EXPERIMENT_GUIDE.md`、`evidence/bench/formal30/run.json` | 条件/评分定义可追溯 | 完成 |
| 可断点续跑 runner | `scripts/bench/run_formal.py`、`run_calibration.py`、`run_gn20_confirmation.py` | 同 `--out` 续跑、配置签名校验 | 完成 |
| 校验和与证据封存 | `evidence/bench/checksums.sha256`、`evidence/bench/masknet_final_seal/` | `sha256sum -c` 全过 | 完成 |
| 文档与个人报告 | `README.md`、`docs/PERSONAL_MODULE_REPORT.md`、`docs/DELIVERY.md`、`PROGRESS.md` | 路径可打开、数字与证据一致 | 完成 |

---

## 2. 创新加分证据（按“发现—验证—归因—改进”四维）

### 2.1 发现问题

| 问题 | 证据 | 关键数值 | 可声称 | 不可声称 |
|---|---|---|---|---|
| A_T presence 正常但 payload 近随机 | `docs/bench/AT_PAYLOAD_DIAGNOSIS.md`；`evidence/bench/diagnostics/at_payload.json`；`evidence/bench/formal30_analysis/` | 位窗全对 **0/180**；位准确率 0.508–0.552；presence 0.943–0.954 | 定位到适配 decoder 的消息条件化崩塌 | 不能推广为 AudioSeal 官方模型失效 |
| PA-TFM 高 SNR、低检测 | `docs/bench/PATFM_DIAGNOSIS.md`；`evidence/bench/diagnostics/patfm.json` | SNR 34.72 dB、PESQ 4.642；检测 **0/30 × 6 条件**；掩码均值 A 0.1126 / P 0.0406 | 默认掩码过度衰减导致水印能量不足 | 不能称为论文 PA-TFM 数值复现 |
| 历史 MaskNet_AT_P 近恒等 | `docs/bench/METHOD_IDENTITY.md`；`evidence/bench/formal30_analysis/figures/masknet_saturation.png` | 掩码均值 A 0.9980 / P 1.0000；相对 Parallel_AT_P 残差 −68.5 dB（NA） | 历史权重不能替代论文 MaskNet | 不能作为论文路由消融 |
| MaskNet(A,P) 训练塌缩为 A-only | `docs/bench/MASKNET_PHASE01_REPORT.md`；`evidence/bench/masknet_phase01/` | 400 步；`m_A=0.99997`、`m_P=0.000206`；P public 下界 **−0.9953** | 单批 pilot 的通道塌缩可复现、可诊断 | 不能外推为论文设计失败 |

### 2.2 验证问题

| 验证 | 证据 | 关键数值 | 可声称 | 不可声称 |
|---|---|---|---|---|
| 阈值迁移 pilot（预注册） | `docs/bench/THRESHOLD_TRANSFER_DESIGN.md`、`THRESHOLD_TRANSFER_PILOT.md`；`evidence/bench/calibration_pilot/` 与 `_analysis/` | 1,260 条记录；H2 仅 P/GN20 触发：固定阈值 TPR 0.600 vs oracle 1.000；H1/H4 未触发；H3 仅弱信号 | 方向性信号存在 | 不报告 1% FPR 下的 TPR；20 条负例不足 |
| GN20 确认（冻结阈值） | `docs/bench/GN20_CONFIRMATION_REPORT.md`；`evidence/bench/gn20_confirmation/` | C2 **19/30 = 0.633**；C3 **30/30**，FPR **1/100**；C4 FPR **11/100**；配对 ΔTPR +0.367、ΔFPR +0.010 | 独立 30 正/100 负上复现 TPR 损失；条件校准可恢复但付 FPR 代价 | 不是无代价改进；不声称 TPR@1%FPR |
| 数据泄漏审计 | `evidence/bench/gn20_confirmation/split_audit.json`、`run_meta.json` | 校准/测试说话人、话语 ID、源音频 SHA-256 无交集；`test_used_for_fit=false` | 阈值只用校准集拟合、测试只评一次 | 不能扩展到未覆盖说话人分布 |
| MaskNet Phase 1b 冻结门槛 | `docs/bench/MASKNET_PHASE1B_PROTOCOL.md`（2026-11-27T12:43:23Z）；`evidence/bench/masknet_phase1b/screening.json` | S1–S6 全量记录；`any_pass=false`；判定 `PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH` | 按训练前冻结规则停止 | 不得事后修改 S3/S4 |

### 2.3 分析原因

| 归因 | 证据 | 关键数值 | 可声称 |
|---|---|---|---|
| A_T 失败在 decoder 消息条件化 | `docs/bench/AT_PAYLOAD_DIAGNOSIS.md` | encoder 与官方 A 相同；decoder 相对差约 6.48%；官方 decoder 位准确率≈1、A_T≈0.5 | 有组件互换与位级对照支撑 |
| PA-TFM 失败在掩码过度衰减 | `docs/bench/PATFM_DIAGNOSIS.md` | 掩码和均值 0.1532；逐片段最大 A 0.417–0.465、P 0.163–0.233 | 有掩码统计与检测对照支撑 |
| GN20 退化来自绝对分数标定漂移 | `docs/bench/GN20_CONFIRMATION_REPORT.md` | GN20 AUC **0.9997**；正例均值 0.999→0.644、负例均值 0.031→0.005 | 排序几乎不变、阈值整体失配 |
| MaskNet 被 A 检测梯度主导 | `docs/bench/MASKNET_PHASE1B_REPORT.md`、`MASKNET_RESEARCH_CHAPTER.md` §3 | AudioSeal 对 trunk 占比 83.9%→94.6%；对 `m_P` 梯度 1.631→2.043；A/P 对 `m_P` 倍数 17.7×→302× | H2 成立；不是“P 完全无梯度” |
| P 通道 sigmoid 饱和使梯度消失 | 同上 §3.2；`evidence/bench/masknet_phase1b/stage11_diagnostics/` | P 末层梯度 0.4728→0.0207→0.00509；P mask std 0.00129→0.00019 | H3 成立；整体饱和 |
| reg 项不是主因 | 同上 §3.3 | reg 占 `m_P` 梯度约 0.0115%；余弦 −0.0136；符号冲突 51.6% | H1 不成立 |

### 2.4 提出并验证改进

| 改进 | 证据 | 结果 | 判定 |
|---|---|---|---|
| GN20 条件独立校准并冻结阈值 | `docs/bench/GN20_CONFIRMATION_REPORT.md` | TPR 19/30→30/30；FPR 0/100→1/100；低阈值用于 Clean 时 FPR 11/100 | **有效但有代价**，不是无代价改进 |
| 固定系数扫描 `(α,β)` | `docs/bench/MASKNET_PHASE1B_REPORT.md` §扫描；`evidence/bench/masknet_phase1b/scan.json` | 81 点、3 个 clean 可行点；选 `(0.75,0.875)`：A 0.9850 / P 0.9995 / SNR 16.65 dB；GN20 低于 Parallel | 证明 clean 可行区存在；**不是自适应路由** |
| `det_norm`（检测损失归一化） | `MASKNET_RESEARCH_CHAPTER.md` §5.1；`evidence/bench/masknet_phase1b/screening.json` | P public 0.0243→**0.99194**；S4 六项全过（最紧 P public −0.01530）；S5 0.4245/0.3951；S6 0.96765；**S3 失败**：A 均值 0.94974 > 0.90 | **部分改善，未通过**；不得写成通过 |
| `init_lr` / `balance_p8` / `min_floor` | `MASKNET_RESEARCH_CHAPTER.md` §5.2–5.4 | 分别延迟塌缩、全开、P 仍不足；均未通过 S1–S6 | 负结果保留 |
| 可断点续跑与说话人聚类 bootstrap | `scripts/bench/run_formal.py`、`analyze_formal.py`、`run_gn20_confirmation.py` | 同配置签名拒绝混写；区间以 10 位说话人为重采样单位 | 工程可复现性改进 |

---

## 3. 评分维度对照摘要

| 维度 | 本项目最高可声称 | 支撑证据 |
|---|---|---|
| 基础完成度 | 机制复现 + 缩小版基础实验 + 诊断 pilot 全部完成，证据可校验 | 第 1 节 |
| 发现问题 | 4 个真实异常/失败被定位并量化 | 第 2.1 节 |
| 验证问题 | 预注册 pilot + 独立确认实验，阈值冻结、数据隔离 | 第 2.2 节 |
| 分析原因 | 每个异常都有组件级/梯度级/分布级归因 | 第 2.3 节 |
| 提出并验证改进 | GN20 条件校准有效但有代价；`det_norm` 部分改善但判负 | 第 2.4 节 |
| 工程与可复现性 | 服务、runner、校验和、封存包 | 第 1 节 |

---

## 4. 统一不可声称清单

1. 不是论文 5 系统 × 14 条件的全量数值复现；
2. 不是作者官方 `MaskNet(A,P)`，未加载作者路由器权重；
3. 自适应路由未通过本项目冻结筛选，`det_norm` 只是“仅差 S3”；
4. 不声称 TPR@1%FPR；
5. 不声称 GN20 条件校准是“无代价改进”；
6. 不把 `A_T` 用于 payload 结论；
7. 不把 `PA-TFM` 与论文 PA-TFM 数值对比；
8. 不把历史 `MaskNet_AT_P` 当作论文路由；
9. 不把浏览器人工验收标为已完成；
10. 不把合成演示音频描述为真人语音。