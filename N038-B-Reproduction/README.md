# N038 · 音频水印论文复现（B 角色代码）

本仓库是论文 **“A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security”**（Patil、Shelke、Hiran，*Multimedia Tools and Applications* 85, 725, 2026）的 **B 角色独立复现、对照实验和跨端验证代码**。它不是作者官方代码。

**English summary.** Independent role-B reproduction of the N038 audio-watermarking paper: baseline networks, attacks, metrics, security-control round trips, and cross-end verification. It is not the official paper implementation. A's main SC-SGELU-DCNN/GFEVO/PC-DWT/CSVD/BCC implementation and V4 extension are external and not redistributed here.

## 仓库能展示什么

B 角色负责的是“独立验证”而不是主方法本身：

- 复现并对照 **CNN、DCNN、DNN、DBN**，包括 DBN 的逐层 RBM 预训练、DNN/DBN v2 的输入标准化和归一化，以及 DCNN 激活消融；
- 做 **Adam / SGD、激活函数、训练预算** 的受控对照；
- 实现高码率 **QIM、SSAW、Phase Coding** 本地基线；
- 做 **MP3、变速、低通、噪声、增益、音高、抖动、删除、静音** 等攻击评测；
- 汇总 BER、完整图、Accuracy、Precision、Recall、F1、MCC、Kappa、置信区间和配对检验；
- 实现 **ECC、RSA、DH、ElGamal** 功能对照和 BCC 功能核对，并对论文安全表的可复现性作边界说明；
- 对 A 的 A48 冻结接口和 V4 扩展做独立复跑/跨端核对，保留失败案例。

A 角色的主方法实现、A48 冻结权重、V4 实现和 V4 权重不在本仓库中。B 的 A48 适配器会按需调用 A 的交接包，见下文。

## 主要结果

以下都是本项目的本地实验记录，不是论文作者报告的数字；不同数据集、训练预算、攻击定义和采样口径下不可直接与论文表格逐项对齐。

| 实验 | 结果 |
|---|---|
| A48 主方法，干净验证（B 本地 a_local） | BER **0.85994%**，30,292/3,522,560 位；完整恢复 **3,093/3,440** 张图 |
| A48 主方法，固定测试划分 | BER **0.54432%**，完整恢复 **5,277/5,880**；测试录音曾参与早期开发，**不是独立盲测** |
| V4 扩展，B 独立复跑，干净 | 纠错前 0.17479%，纠错后 **0.00000%**，完整 **3,440/3,440** |
| V4 扩展，B 独立复跑，1.05 倍变速 | 纠错前 0.35619%，纠错后 **0.00000%**，完整 **3,440/3,440** |
| V4 扩展，B 独立复跑，MP3 64 kbps | 纠错后 **2.03798%**，完整 **1,596/3,440** |
| V4 扩展，B 独立复跑，4 kHz 低通 | 纠错后 **25.43230%**，完整 **0/3,440** |

V4 是 A 的新增扩展，使用 512 位纠错冗余和 392 字节公开位置图，**不能替换论文原版 A48 的基线结果**。A48 和 V4 在干净/变速条件下表现不同，低通失败，MP3 两端结果也因 FFmpeg 版本不同而分别报告。详细数据见：

- [B 端结果报告](results/a48_exact/REPORT.md)
- [分类指标附录](results/a48_exact/CLASSIFICATION.md)
- [安全对照边界](results/a48_exact/SECURITY.md)
- [训练预算补充](results/a48_exact/BUDGET.md)
- [方法汇总](results/a48_exact/summary.csv)
- [完整验证热力图](results/a48_exact/conditions.png)
- [V4 跨端对照](reports/V4_comparison.md)
- [B 独立 V4 返回包](reports/B_to_A.zip)

![验证集各攻击形式的 BER](results/a48_exact/conditions.png)

## 目录结构

```text
N038_B_GitHub/
├─ src/n038b/              B 角色实现：模型、训练、攻击、指标、传统基线、安全对照、A48 适配器
├─ scripts/               训练、评测、汇总、报告和 A48 交接导入脚本
├─ tests/                 单元测试（A48 集成测试在缺少 A 交接包时自动跳过）
├─ configs/               基线、攻击、训练、论文核对配置
├─ data/                  只有清单（manifest），不包含原始音频
├─ docs/                  B 角色决策、结果记录、论文审计和开发说明
├─ results/a48_exact/     选定公开结果表、报告和图表；不含权重/原始音频
├─ reports/               B 的 V4 独立验证和 A48 跨端 PCM 复核证据
├─ pyproject.toml
├─ requirements.txt
└─ requirements-dev.txt
```

## 快速开始

需要 Python 3.10+；本项目在 Windows 11、Python 3.13.9、NumPy 2.3.5、SciPy 1.16.3、PyTorch 2.9.1 下验证过。完整训练和 MP3 需要安装 PyTorch、soundfile、librosa、FFmpeg 等依赖。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m n038b.cli --help
```

Linux/macOS 使用对应的 `.venv/bin/python`。如果只跑单元测试，A48 交接包缺失时对应的集成测试会跳过；B 的基线、攻击、指标、安全对照代码仍会运行。当前快照在本机验证为 **23 passed, 3 skipped**（3 个被跳过的是需要 A 的 A48 交接包的集成测试）。

### 独立运行 B 的主要基线代码

`src/n038b` 中的模型、训练、攻击、指标、传统基线和安全对照只依赖 Python 包，不依赖 A 的主方法实现：

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m n038b.cli security --output results/security_check.json
```

训练脚本需要提供音频数据；具体参数见 [开发说明](docs/README_DEVELOPMENT.md) 和 [ROLE_B_DECISIONS.md](docs/ROLE_B_DECISIONS.md)。由于仓库不含原始音频，直接运行所有历史脚本不会全部成功。

## A48 和 A 的交接包

B 的 A48 适配器 `src/n038b/a48.py` 接入的是 **A 的冻结 A48 接口**。A 的代码和权重没有作为本仓库的代码重新发布。需要复跑 A48 主方法、`a_local`/Adam/SGD 同架构对照和原始回放时：

1. 取得 A 的 `N038_A48_B.zip`；
2. 运行 `python scripts/import_a48_handoff.py <path-to-N038_A48_B.zip>`，把交接包导入 `external/a48_<hash>/` 并生成 `results/a48_import_receipt.json`；
3. 如要重建原始 35 份输入/回放，需要 A 的 `N038_A48_results.zip`、音频原文件以及原项目的 `data/cache` 布局。详见 [A48 实验结果](docs/A48_RESULTS.md) 和 [A 交接复核](docs/A48_HANDOFF_REVIEW.md)。

没有 A 的交接包时，`tests/test_a48_integration.py` 会跳过。A48 主模型和 V4 的进一步说明由 A 的交接文档提供。V4 独立验证的 B 端证据在 [reports/B_to_A.zip](reports/B_to_A.zip)。

## B 角色与 A 角色的分工

| 内容 | 归属 | 本仓库 |
|---|---|---|
| SC-SGELU-DCNN、PC-DWT/CSVD、GFEVO、BCC 主方法；A48 主权重；V3/V4 | A | 不包含；B 通过适配器读取 A 的交接包 |
| CNN/DCNN/DNN/DBN 对照、DBN 预训练、v2 修正、激活消融 | B | 包含 |
| Adam/SGD、传统 QIM/SSAW/Phase、攻击与统计 | B | 包含 |
| ECC/RSA/DH/ElGamal 功能对照、BCC 功能核对与安全边界 | B | 包含 |
| A48 跨端复核、V4 独立复跑、失败结果保留 | B 执行，A 提供 A48/V4 接口 | 代码与证据分别保留 |

## 结果边界和已知限制

- 论文没有给出完整基线结构、传统方法参数、攻击强度定义和安全百分比公式；本仓库采用本地可执行解释，不冒充作者原始实现。
- 代码仍存在 **seed 129 敏感性**；10 轮正式权重没有因单种子异常被替换。20 轮结果只作为诊断。
- **DCNN+sigmoid** 在当前本地 DCNN 上没有正常训练成功；**SSAW** 的干净 BER 也较高；这些负结果保留在结果表中。
- **A48 在 1.05 倍变速**下表现差；V4 扩展在该条件恢复全部图像，但 **4 kHz 低通**后完整图为 0。V4 不能替代 A48 原版结果。
- **BCC 是研究性可逆映射，不是标准密码系统**；论文表 4、5、12 的 security level 缺乏可计算定义，维持 **NA**，不生成 96% 等数字。
- 当前固定测试集曾参与早期开发，不是独立盲测；没有完整的 41 条全时长协议。
- 按项目当前约定，20 人 MOS 未开展；没有主观听评结论。`docs/MOS.md` 保留流程说明。
- 完整逐种子权重、原始音频、A 的交接包、A 的 V4 代码和大规模结果缓存不随本仓库分发；`results/` 是选定的公开安全结果快照。

## 引用与致谢

论文：Patil, Shelke, Hiran. *A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security*. Multimedia Tools and Applications 85, 725 (2026). DOI: [10.1007/s11042-026-21865-8](https://doi.org/10.1007/s11042-026-21865-8)。

A 角色提供了 A48 冻结接口、原始交接结果和 V4 扩展；本仓库的 A48 对照、跨端复核和独立 V4 验证以这些交接为基础。原始音频、A 的代码/权重以及论文 PDF 的版权归各自权利人所有。

## 许可

本整理版尚未自动添加 `LICENSE` 文件；公开发布前请由作者确定许可证（例如 MIT 或 CC BY-NC 4.0），并注意论文、A 角色交接内容和原始音频的版权/使用约定。不要把 BCC 研究映射用于实际数据保护。
