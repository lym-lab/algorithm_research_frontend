# A095 语音匿名化 · 最终交付入口

- 论文：*Voice Anonymization Made Simple: Training-Free Anonymization with Projected Classifier-Free Guidance*
- 官方代码：<https://github.com/xs125-stack/voice_anon_simple>（GPL-3.0）
- 复现范围：官方 Seed-VC V2 + A095 Projected CFG 推理管线、CPU 适配、正式对比实验、
  课程平台 FastAPI 服务与前端接入
- 交付日期：2026-11-27
- 运行标识：`formal30_20261121_cpu`（30 条样本 × 9 方法）
- 平台方法 ID：`a095_voice_anonymization`

> 本目录同时保留了官方仓库 README。本项目新增的入口、复现、验收与证据文件
> 均为独立文件，未改写论文算法，未训练或微调任何模型。

> 归档说明：本目录随 fork 仓库 `algorithms/a095/` 提交，由原 ECS 工作区精简迁移而来。
> 模型权重、HF 缓存、原始音频/raw 数据与波形/频谱大图不随仓库分发，获取方式与校验值见
> `README.md`。`work/evidence/` 下的封存证据保持原字节（其中的主机绝对路径为历史记录）；
> 其余文档命令均以 fork 仓库根目录为当前目录、使用相对路径。2026-12-22 展示样例已替换为
> LibriSpeech CC BY 4.0 女声，当前样例数值见 `README.md` 与仓库根目录 `README.md`。

## 1. 方法身份

| 项 | 内容 |
| --- | --- |
| 官方方法 | Seed-VC V2 两阶段管线：AR 内容生成 → CFM 条件扩散 → BigVGAN 声码器；A095 在 CFM 的三支条件上构造说话人/内容方向，并用 Projected CFG 从更新中移除源说话人方向 |
| 官方预设 | `smooth21`：projection=smooth、kernel=21、scale1=1.1、scale2=2.8、30 步 |
| 权重来源 | 官方发布的 Seed-VC V2 / A095 预训练权重与 Hugging Face 缓存（约 3.1 GB HF + 856 MB `pretrained/`），未修改 |
| 本项目新增 | CPU 运行适配（HuBERT float32、BigVGAN 诊断开关）、批量实验框架、CAM++/ECAPA/WER/削波指标、FastAPI 服务、平台方法 JSON 与真实样例 |
| 未做 | 模型训练/微调、论文算法改写、主观听测、ASV EER 协议、GPU 性能结论 |

CPU 适配只影响运行设备与数值精度，不改变官方方法定义；所有正式输出均来自官方
`inference_v2.convert_voice_v2` 代码路径。详见 `experiments/README.md` 与
`work/evidence/delivery/reproduction/cpu_patches.diff`。

## 2. 结论摘要（含负面结果）

正式实验：LibriSpeech dev-clean 30 条完整句（15 男/15 女、30 名不同说话人），
9 种方法、同源同 seed（1234）、30 步、CPU。270/270 对成功，20/20 完整性检查通过，
Seed-VC 内置匿名基线通过 12/12 因果审计。

| 结论 | 数字 |
| --- | --- |
| Smooth-21 相对 Seed-VC Baseline 的 CAM++ 相似度 | −0.044（95% CI [−0.069, −0.019]，p=0.001） |
| 同一对比的 ECAPA 相似度 | +0.004（CI 跨 0），与 CAM++ 方向不一致 |
| Smooth-21 逐句 WER | +0.021（CI 跨 0）；语料 WER +0.017（bootstrap [0.000, 0.037]） |
| CAM++ 与 ECAPA 逐句相关 | 约 0.10；7 个非基线方法方向全部不一致 |
| 2×2 消融：随机目标（RT）主效应 | 不显著 |
| 2×2 消融：投影项主效应 | CAM++ 显著升高（No-RT +0.015、RT +0.011，p<0.01），隐私代理变差 |
| 削波 | 240/240 条输出声码器 clamp 前峰值 >1；PCM16 削波 6.19–8.47%；7 种幅值控制可降到 0%、WER 不变，但 CAM++ 略升（+0.011 至 +0.022） |

**准确表述**：CAM++ 视角下 Smooth-21 有小幅、统计显著的隐私代理改善；ECAPA 不
复现该方向，WER 点估计略差；投影项与随机目标在本 run 中未表现出预期增益；
削波可被工程控制消除，但没有带来隐私或内容收益。不能宣称“稳健的隐私提升”，
也不能把负面结果改写为成功。完整数字见
`work/evidence/formal30_20261121_cpu/PERSONAL_MODULE_REPORT.md`。

平台真实 E2E（2026-11-20，AR 资产修复后）：job `f998d8bf7543`，4 秒男声、
Smooth-21、30 步，请求墙钟 340.07 秒，CAM++ 0.324211，输出 22050 Hz / 5.074 秒。
修复前的 job `95b80a8baf39` 使用错误 AR 资产，仅作为审计证据保留。

2026-12-22 展示样例（LibriSpeech dev-clean 2277-149896-0034，4.005 s 女声，CC BY 4.0）
在华为云 8 vCPU 实例真实重跑 Smooth-21 / 30 步：job `9d02acef0b67`，CAM++ 0.129394，
输出 22050 Hz / 7.129 s（314,412 B），推理 109.9 s、总耗时 113.41 s；文件与来源见
仓库根目录 `public/samples/a095_voice_anonymization/`。

## 3. 交付文件导航

| 文件/目录 | 用途 |
| --- | --- |
| `PROJECT.md` | 本文件，交付入口与结论边界 |
| `REPRODUCTION.md` | 从零复现环境、数据、正式实验、服务与校验 |
| `BROWSER_ACCEPTANCE.md` | 浏览器人工验收步骤与记录表 |
| `METHOD_DISPLAY_AUDIT.md` | 网页方法名称、权重来源、算法身份与实验结论审计 |
| `ARCHIVE_SHA256SUMS` | 本归档目录（模型权重与缓存除外）的清单与校验和 |
| `experiments/` | 批量实验框架（9 方法、可断点续跑） |
| `platform/` | FastAPI 服务、验证脚本、部署示例（平台前端接入在仓库根目录 `public/`） |
| `platform/API.md` | 服务接口契约 |
| `work/scripts/eval_speaker.py` | CAM++ 说话人相似度指标 |
| `work/inputs/` | 原工作区 4 秒源语音（旧男声，未随归档分发）与女性 AR 参考；展示样例改用 `public/samples/a095_voice_anonymization/input.wav`，AR 参考与 `platform/service/assets/ar_reference_female_4s.wav` 相同 |
| `work/evidence/delivery/` | 服务、平台、复现、行为测试证据（122 个文件，约 7.2 MB，完整归档） |
| `work/evidence/formal30_20261121_cpu/` | 正式实验证据包（封存全量 203 个文件、约 85.6 MB；归档为 92 个文本/表格/图文件、约 5.1 MB，省略 `raw/`、`audio/` 与波形/频谱大图，保留原始 `checksums.sha256`） |
| `work/experiments/results/formal30_20261121_cpu/` | 完整 run 目录（未随归档分发，可按 `REPRODUCTION.md` 重跑生成） |
| `voice-anon-simple/Projected CFG Anonymization/` | 官方代码（本地权重 `pretrained/` 不随归档分发） |

## 4. 快速启动

### 4.1 算法服务（127.0.0.1:8000）

```bash
cd algorithms/a095/platform/service
./start.sh
curl -s http://127.0.0.1:8000/healthz
```

### 4.2 前端预览（127.0.0.1:4174）

```bash
cd <本仓库根目录>
npm run preview -- --host 127.0.0.1 --port 4174
```

打开 <http://127.0.0.1:4174/#/methods/a095_voice_anonymization>。方法页由平台读取
`public/methods/a095_voice_anonymization.json` 生成；`dist/` 已构建且与当前
`public/` 逐字节一致。

### 4.3 远程浏览器（SSH 隧道）

```bash
ssh -L 4174:127.0.0.1:4174 -L 8000:127.0.0.1:8000 root@<ECS_IP>
```

浏览器访问 `http://127.0.0.1:4174`，API 仍为 `http://127.0.0.1:8000/process`。
详细步骤与检查项见 `BROWSER_ACCEPTANCE.md`。

### 4.4 一组真实请求（CLI）

```bash
cd algorithms/a095
curl -s -X POST http://127.0.0.1:8000/process \
  -F method_id=a095_voice_anonymization \
  -F 'parameters={"projection_preset":"smooth21","diffusion_steps":30}' \
  -F audio=@public/samples/a095_voice_anonymization/input.wav
```

CPU 单任务，4 秒输入在当前 8 vCPU 实例约 85–115 秒（旧 3.6 GB 实例约 6 分钟）；
请求会同步等待。结果 URL 为相对路径 `files/<job_id>/...`。

## 5. 证据与校验

```bash
cd algorithms/a095
sha256sum -c ARCHIVE_SHA256SUMS

(cd work/evidence/acceptance_20261216 && sha256sum -c checksums.sha256)   # 7/7
(cd work/evidence/delivery && sha256sum -c checksums.sha256)             # 68/68
# formal30_20261121_cpu 为精选子集：checksums.sha256 保留原始 203 项封存清单，
# 已收录的 90 个文件与清单逐项一致（校验命令见 README.md）
```

- `work/evidence/delivery/manifest.json`：交付前审计、权重清单、平台测试、
  AR 修复、行为测试与成功任务；
- `work/evidence/formal30_20261121_cpu/evidence-manifest.json`：全量证据包元信息
  （203 个文件、85,603,118 字节、总体 `pass`；归档为精选子集）；
- 正式 run 的完整性判定：`analysis/completeness.json`，20/20 PASS；
- 基线因果审计：`audit/baseline_audit.json`，12/12 PASS。

## 6. 部署状态（2026-11-27；2026-12-22 华为云续测）

- 本机：FastAPI 仅监听 `127.0.0.1:8000`，前端预览仅监听 `127.0.0.1:4174`；
  未开放公网端口，未安装 nginx/systemd 生产单元。
- 华为云：已提供 `platform/deploy/nginx-a095.conf.example` 与
  `platform/deploy/a095.service.example`，以及 `platform/README.md` §6 的部署步骤；
  本轮未改动云资源、未新开公网入口。
- 2026-12-22 华为云验证：`ecs-743c`（Ubuntu 22.04.5，8 vCPU / 15.2 GiB，无 GPU）上
  服务与前端预览通过健康检查，展示样例真实推理 job `9d02acef0b67` 完成；记录见仓库根
  目录 `docs/deployment/ecs_verification.json`。
- 服务无内置鉴权；公网长期开放需在网关加限流/WAF，或仅在演示时段开放。
- 服务重启后内存中的任务查询丢失，结果文件保留至 `A095_RETAIN_HOURS`（默认 24 小时）。

## 7. 限制与非声明

1. 单一 seed、30 条样本、30 名说话人；AR 与扩散采样未固定随机种子，输出不逐字节复现。
2. CAM++/ECAPA 余弦只是客观说话人相似度代理，不是 ASV EER，也不是主观匿名性。
3. Whisper WER 不是主观可懂度；未做人类听测。
4. 削波控制实验仅 6 条样本 × 2 方法，结论不外推到全部数据。
5. CPU 推理时间与内存不代表 GPU；当前服务为单 worker、单队列的 CPU 演示配置。
6. 未做自动化浏览器点击验证（环境无浏览器，Playwright/Chromium 安装被策略拒绝）；
   页面契约由平台测试与真实 `runAlgorithm()` 脚本覆盖，最终点击验收需人工完成。
7. 本项目不声称复现论文全部数值，也不声称 A095 已获得稳健的隐私提升；
   所有负面结果见个人模块报告第 3–5 节。
8. 仅用于研究与课程展示；上传语音前需确认拥有处理授权。