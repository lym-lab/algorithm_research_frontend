# A_T Payload 诊断报告

**日期**：2026-11-21  
**对象**：released step-600 adapted AudioSeal（A_T），权重 `weights/generator.pt` / `weights/detector.pt`  
**性质**：只读诊断。未修改权重、未训练、未使用阈值。A_T 是历史发布权重，不等同于论文最终多水印系统。

## 1. 结论

A_T 的 presence 检测正常，但 16-bit payload 失效的根因在 **adapted generator 的 decoder 消息条件坍缩**，不在检测器、采样率、位序、标签或消息嵌入：

- 官方 base generator 在两条真实语音、8 条不同消息下，被 base 与 adapted 两个检测器都 **8/8 精确解码**（presence 1.000，bit accuracy 1.000）。这排除了消息生成、位序、标签、16 kHz 采样率与预处理问题。
- adapted generator 的原始输出被 adapted detector 以 presence 1.000 检出，但 payload 仅 **0/8 精确匹配**，平均 bit accuracy **0.492–0.516**，接近随机；base detector 同样为 0/8。
- 经历史 `constrain(..., "calibrated")` 与 power cap 后，presence 仍为 **0.928–0.952**，payload 仍为 **0/8**，平均 bit accuracy **0.492–0.516**；只有末尾 1–2 位随消息变化。
- 组件替换（共享 base encoder，仅交换 msg_processor / decoder）：
  - base msg + base decoder：8/8 精确；
  - adapted msg + base decoder：**8/8 精确**；
  - base msg + adapted decoder：**0/8**，bit accuracy 0.484–0.516；
  - adapted msg + adapted decoder：**0/8**。
- 因此消息嵌入（msg_processor）仍兼容；失效由 **adapted decoder** 引起。adapted decoder 对消息方向扰动的输出增益比 base decoder 低约 2–2.5 倍（message/random 输出 RMS 比 0.31 vs 0.76），但仍响应随机扰动，不是死网络。
- 历史训练目标没有 bit/message loss：随机消息仅作为输入，generator loss 只有 presence BCE、感知/残差惩罚与可选 ST 一致性（`history-cebe3e6/src/audioseal_st/train.py:70,113-130`）。这与 decoder 学会忽略消息方向一致。

**影响**：A_T 在正式实验中只能作为 **presence-only 诊断对照**，不能报告 payload 复现。恢复 payload 需要重新训练/修正 decoder，属于用户未授权范围；本次未做任何权重修改。

## 2. 证据

| 项目 | 路径 |
|---|---|
| 脚本 | `scripts/bench/diagnose_at_payload.py` |
| JSON（逐消息/逐检测器位串、概率、组件替换、权重差异） | `evidence/bench/diagnostics/at_payload.json` |
| 汇总表 | `evidence/bench/diagnostics/at_payload.md` |
| 运行日志 | `evidence/bench/diagnostics/at_payload.log` |

运行命令：

```bash
cd algorithms/a045
./.venv/bin/python scripts/bench/diagnose_at_payload.py 2>&1 \
  | tee evidence/bench/diagnostics/at_payload.log
```

输入：`test:5694-64029-0028`（6.06 s）与 `test:6241-66616-0010`（9.4 s），来自两位独立测试说话人。8 条消息覆盖原消息、反转、取反、全 0、全 1、两种交替与一条固定随机串。

## 3. 逐消息/逐检测器结果

两条 clip 的结论一致，下表给出范围：

| 波形来源 | 检测器 | 不同位串数 | 精确匹配 | 平均 bit accuracy | presence 范围 |
|---|---|---:|---:|---:|---|
| base generator | base detector | 8 | 8/8 | 1.000 | 1.000–1.000 |
| base generator | adapted detector | 8 | 8/8 | 1.000 | 1.000–1.000 |
| A_T raw | base detector | 1–2 | 0/8 | 0.484–0.508 | 0.681–0.804 |
| A_T raw | adapted detector | 1–4 | 0/8 | 0.492–0.516 | 1.000 |
| A_T constrained | base detector | 1–4 | 0/8 | 0.492–0.516 | 0.470–0.609 |
| A_T constrained | adapted detector | 2–3 | 0/8 | 0.492–0.516 | 0.928–0.952 |
| A_T constrained + power cap | base detector | 1–4 | 0/8 | 0.492–0.516 | 0.470–0.605 |
| A_T constrained + power cap | adapted detector | 2–3 | 0/8 | 0.492–0.516 | 0.928–0.952 |

解码位串不是请求消息，且随输入 clip 变化：

- clip 1，A_T raw，base detector：8 条消息全部为 `0011001101001101`；
- clip 1，A_T raw，adapted detector：多数为 `0011011101000101`，少数在末尾 1–2 位变为 `...1111`/`...0111`；
- clip 2，A_T raw，adapted detector：8 条消息全部为 `0011011101000111`。

即：输出中存在由输入音频决定的固定消息样成分，请求消息只造成极小的末位扰动。

## 4. 组件替换定位

base encoder 与 adapted encoder 权重完全相同（max abs diff 0），因此共享 encoder，只交换消息处理器与 decoder：

| 组合 | base detector | adapted detector |
|---|---|---|
| base msg + base decoder | 8/8 精确，bit acc 1.000 | 8/8 精确，bit acc 1.000 |
| adapted msg + base decoder | **8/8 精确，bit acc 1.000** | **8/8 精确，bit acc 1.000** |
| base msg + adapted decoder | 0/8，bit acc 0.484–0.508 | 0/8，bit acc 0.484–0.516 |
| adapted msg + adapted decoder | 0/8，bit acc 0.484–0.516 | 0/8，bit acc 0.492–0.516 |

交换 adapted msg_processor 不破坏消息；交换 adapted decoder 立即复现坍缩。结论：decoder 是必要且充分的失效环节。

## 5. 权重与消息方向敏感性

| 模块 | 相对权重差 | cosine | max abs diff |
|---|---:|---:|---:|
| encoder | 0.0000 | 1.000000 | 0.0000 |
| msg_processor | 0.0073 | 0.999973 | 0.0254 |
| decoder | 0.0648 | 0.997899 | 0.0717 |

- 两条 clip 的 msg_processor 输出消息差 RMS：base 3.2663，adapted 3.2631（几乎不变）。
- 固定 encoder hidden，仅替换 decoder：
  - base decoder 的 message/random 扰动输出 RMS 比：0.763 / 0.759；
  - adapted decoder：0.312 / 0.297。
- adapted decoder 对随机扰动的输出 RMS 反而略高（约 0.0021 vs base 0.0015–0.0018），说明它没有“死掉”；它是对消息方向的选择性显著下降。

## 6. 训练目标证据

历史训练脚本使用随机 16-bit 消息，但：

- detector loss：presence BCE（正/负/噪声负样本）；
- generator loss：presence BCE + 感知/残差谱惩罚 + 可选 ST 一致性；
- **没有 bit loss、没有消息分类/回归损失**。

对应位置：`history-cebe3e6/src/audioseal_st/train.py:70,113-130`。这能解释 decoder 在保持 presence 的同时放弃消息条件。

## 7. 局限

- 2 条 clip、8 条消息，覆盖两种说话人；未做逐层神经元/通道级定位。
- `constrain` 与 power cap 使用历史实现，presence 分数不是校准概率。
- 未尝试任何修复或再训练；不对论文最终 A_T 权重作推断。
- 结论仅针对发布的 step-600 权重。

## 8. 对正式实验的约束

- A_T 行的 payload 字段保留原始数值，但报告中必须标注 **payload 未复现（≈随机）**。
- 不得用 A_T bit accuracy 支撑“消息嵌入在多水印中仍可用”的结论。
- A_T 仅用于 presence、音质、攻击鲁棒性与 MaskNet 路由诊断。