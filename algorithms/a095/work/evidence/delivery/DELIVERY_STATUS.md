# A095 最终交付状态

- 日期：2026-11-27
- 正式 run：`formal30_20261121_cpu`
- 个人模块报告：`work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md`
  （sha256 `fe8c8e6bd41bb93d24fc7c2830a8f385a0bbdbbb954478c9fb7467b4b451d71d`）
- 正式证据包：203 个文件、85,603,118 字节，`overall=pass`，`checks_failed=[]`

## 1. 交付完成情况

| 交付项 | 状态 | 位置 |
| --- | --- | --- |
| 个人模块报告 | 完成；数字与结论未改动 | `work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md` |
| 项目入口/README | 完成 | `PROJECT.md`、根 `README.md` 顶部导航 |
| 复现说明 | 完成 | `REPRODUCTION.md` |
| 接口文档 | 完成 | `platform/API.md`、`platform/README.md` |
| 创新评分证据表 | 完成 | `work/evidence/delivery/INNOVATION_EVIDENCE.md` |
| 证据包索引 | 完成 | `work/evidence/delivery/README.md`、本文件 |
| 浏览器验收步骤 | 完成（待人工执行） | `BROWSER_ACCEPTANCE.md` |
| 方法身份/网页文案审计 | 完成 | `METHOD_DISPLAY_AUDIT.md` |
| 最终交付清单 | 完成 | `DELIVERY_MANIFEST.sha256` |

## 2. 2026-11-27 展示修正

服务成功消息、`metrics.json` 的 implementation 字段与方法 JSON 摘要原先固定写
Smooth-21；现改为按实际预设显示/记录，方法 JSON 注明默认 Smooth-21、可切换
Global/Token。修正只改文案，不改推理、参数、权重或历史结果；Smooth-21 消息与
历史 E2E 逐字一致。旧源码快照保留，新快照为
`work/evidence/delivery/config-snapshot/service-source-20261127.sha256`。

## 3. 未改动的内容

- 正式实验的音频、raw、指标、统计、图与报告未修改；
- `work/evidence/formal30_20261121_cpu/checksums.sha256` 仍为 2026-11-21 版本；
- 个人模块报告 sha256 与正式证据包记录一致；
- 官方代码与权重未修改；
- 未新增训练、未启动 Phase 2/3（A095 本身无 Phase 2/3）；
- 未创建 PR/push；A095 的工作未修改 A045 的代码、权重或实验结果。

## 4. 待人工完成

1. 浏览器人工验收（`BROWSER_ACCEPTANCE.md`）；
2. 华为云全新主机部署演练（`platform/README.md` §6）；
3. 课程小组统一的 Fork/分支/PR 与根 README 重写（本轮明确不做）；
4. 生产 endpoint/CORS 按实际域名调整并重新构建前端。

## 5. 校验入口

```bash
cd /root/research/A095-reproduction
sha256sum -c DELIVERY_MANIFEST.sha256

cd work/evidence/delivery
sha256sum -c checksums.sha256

cd ../formal30_20261121_cpu
sha256sum -c checksums.sha256
```