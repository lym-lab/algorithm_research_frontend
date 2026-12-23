# A095 交付证据包索引

- 目录：`work/evidence/delivery/`
- 生成时间：2026-11-20；2026-11-27 增补展示文案修正快照
- 范围：平台服务、前端接入、离线复现、API 行为、配置与权重清单
- 说明：本包是交付前审计与验证证据；正式 30 条实验证据在
  `work/evidence/formal30_20261121_cpu/`

## 1. 目录与内容

| 路径 | 内容 | 关键事实 |
| --- | --- | --- |
| `manifest.json` | 交付前审计清单 | 项目身份、权重清单、忽略规则、证据组、遗留事项；生成于 2026-11-20，早于 2026-11-27 文案修正 |
| `environment.txt` | 运行环境 | Python、torch、ffmpeg、CPU/内存 |
| `weights-inventory.txt` | 本地权重清单 | `pretrained` 896,571,214 B；HF 缓存约 3.24 GB；不在 git |
| `config-snapshot/` | 配置与源码哈希 | 旧快照 `service-source.sha256`（2026-11-20）保留；新快照 `service-source-20261127.sha256` 记录文案修正后的哈希 |
| `successful-job/` | 2026-11-18 服务任务 `95b80a8baf39` | **使用错误 AR 资产（男性源）**，仅作历史审计，不作为当前基准 |
| `ar-fix/` | 2026-11-20 AR 修复与真实 E2E | 当前基准 job `f998d8bf7543`：340.07 s、CAM++ 0.324211、5.074 s、22050 Hz |
| `reproduction/` | 离线官方管线复现 | `run_smooth21_4s_v2`：CAM++ 0.275995、6.56 s；投影数学检查最大残差 7e-08/1.07e-06 |
| `behavior/` | API 契约、队列、取消、超时 | 400/413/415/422/404、429、504、客户端断连取消；`checks.json` |
| `platform-tests/` | 平台测试与构建 | `npm test` 6/6、`npm run build`、A095 manifest 校验 |
| `experiments/` | 实验数据清单与 pilot 证据 | `data-manifest.json`、`samples.csv`、pilot 目录 |
| `checksums.sha256` | 本包文件校验和 | 逐文件 sha256；2026-11-27 增补新文件 |

## 2. 当前基准与历史记录

| 运行 | AR 资产 | 输出 | CAM++ | 用途 |
| --- | --- | --- | --- | --- |
| 离线 `run_smooth21_4s_v2` | 女性参考 `b319…` | 6.56 s | 0.275995 | 官方 `run.sh` 离线真实推理 |
| 旧服务 job `95b80a8baf39` | 错误（男性源 `01a856…`） | 4.667 s | 0.276114 | 历史审计，不用于当前结论 |
| 新服务 job `f998d8bf7543` | 女性参考 `b319…` | 5.074 s | 0.324211 | 修复后的真实 E2E，当前基准 |

AR 与扩散采样未固定随机种子，上述运行不能逐字节互相复现；时长与相似度差异是
真实随机性，不是回归或伪造。

## 3. 2026-11-27 展示文案修正

为满足“网页展示的方法名称、权重来源、算法身份和实验结论必须准确”，修正了：

- 服务成功消息按实际 `projection_preset` 显示预设名（此前固定 Smooth-21）；
- `metrics.json` 的 `implementation` 改为通用 A095 Projected CFG，预设由
  `effective_config` 记录；
- 方法 JSON 摘要说明默认 Smooth-21、可切换 Global/Token。

修正只改文案，不改推理、参数、权重或历史结果；Smooth-21 消息与历史 E2E 逐字一致。
旧源码快照保留，新增 `config-snapshot/service-source-20261127.sha256`。详见
`../../METHOD_DISPLAY_AUDIT.md`。

## 4. 校验

```bash
cd /root/research/A095-reproduction/work/evidence/delivery
sha256sum -c checksums.sha256
```

正式实验证据包：

```bash
cd /root/research/A095-reproduction/work/evidence/formal30_20261121_cpu
sha256sum -c checksums.sha256
```

最终交付文本/代码清单：

```bash
cd /root/research/A095-reproduction
sha256sum -c DELIVERY_MANIFEST.sha256
```

## 5. 已知限制

- `manifest.json` 生成于 2026-11-20，不包含 2026-11-27 的文案修正；以新快照与
  `checksums.sha256` 为准；
- `platform/service/tests` 为空；服务行为由 `behavior/run_checks.py` 脚本验证，
  未接入 CI；
- 未在全新云主机实际部署；`platform/README.md` §6 为部署说明，不是已执行记录；
- 未做自动化浏览器点击/截图；人工验收见 `BROWSER_ACCEPTANCE.md`；
- 服务无内置鉴权，公网部署需网关限流/WAF；
- 权重未纳入 git；迁移时需单独迁移 HF 缓存与 `pretrained/`。