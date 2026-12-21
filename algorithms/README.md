# 算法代码说明（A015、A034、A112 · 语音生成内容保护平台）

本目录是 A015、A034、A112 课程项目“语音生成内容保护平台”的算法代码快照：一个 FastAPI 服务（`app/`）接入三篇语音内容保护论文的本地复现——MelShield、POP、AWARE。模型权重、Python 虚拟环境、任务数据与生成音频均不入库，来源与放置位置见根目录 README 和 [环境与权重说明](../docs/环境与权重说明.md)。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `app/server.py` | 统一 FastAPI 服务：平台接口（`/api/protect`、`/api/verify`、`/api/methods`、`/api/health`）与标准前端契约接口（`POST /api/process/{method}`、`GET /api/jobs/{job_id}/report`），含 CORS |
| `app/adapters/melshield.py` | MelShield 适配器：DiffWave Mel 提取 → `mel_shield_embed` → DiffWave 声码器重合成 → 非盲解码，输出 PESQ/STOI/比特错误 |
| `app/adapters/pop.py` | POP 适配器：调用本组 `POP/pop_surrogate.py` 的符号梯度优化，输出代理重构损失、扰动 L∞、SNR、PESQ/STOI |
| `app/adapters/aware.py` | AWARE 适配器：16 kHz 重采样 → `embed_watermark` → 冻结随机检测器盲检；每任务保存 `detector.pt`，验证时重建 |
| `app/adapters/audio_io.py`、`base.py`、`gpu_lock.py` | 音频读写/重采样、适配器基类与错误类型、三个适配器共用的一把 GPU 互斥锁 |
| `app/static/` | 本组自研演示页面（非本提交必需，随服务提供完整“保护/验证”闭环） |
| `app/tests/test_api.py` | 12 项 API 测试（适配器打桩，不占用 GPU） |
| `app/requirements.txt` | 后端 Python 依赖清单 |
| `Mel_Shield/` | MelShield 基线代码（`RaynorYutongJin/Mel_Shield` @ `bddfe88`）+ 本组复核工具 `tools/eval_robustness.py` |
| `POP/` | POP 基线代码（`wxzyd123/Pivotal_Objective_Perturbation` @ `38f27f1`）+ 本组新增 `pop_surrogate.py`、`pop_coqui_smoke.py`、`_smoke_official.py` |
| `aware/` | AWARE 基线代码（`deepmark/aware` @ `402041a`）+ 本组新增 `quick_test.py`、`robust_test.py` |
| `docs/三方法对接与验收清单.md` | 实现状态、验收口径、指标记录与与论文的已知差异 |

以下命令和表格路径均相对于 **Fork 仓库根目录**（`algorithms/` 的上一级）；`app/`、`Mel_Shield/`、`POP/`、`aware/` 等简写均指 `algorithms/` 下的同名目录。

## 相对 baseline 的改动

**MelShield**

- 新增 `app/adapters/melshield.py`：把原仓库的 `main.run` 链路拆成平台可调用的适配器，支持 0.3–30 秒音频与 `alpha/key/freq_start/freq_end/bits/seed` 参数，返回期望/解码比特与音质指标。
- 新增 `Mel_Shield/Mel_shield1.0/MelShield/tools/eval_robustness.py`：11 项攻击（重采样、压缩、噪声等）的鲁棒性批量测试，结果见验收清单。
- 用作者自带 `Sample_Audio/*_melshield.wav` 配合相同 clean Mel 做交叉校验，解出的 32 位载荷与本组实现逐位一致。

**POP**

- 新增 `POP/pop_surrogate.py`：按官方 `pretrained_ljs.pth` 张量形状反推的单说话人 VITS 代理（posterior encoder + waveform decoder，`enc_q.*` / `dec.*` 严格加载）；同时兼容 Coqui VITS 权重（`posterior_encoder.*`）。只加载梯度路径上的两个子模块，优化目标与官方 `protect.py` 数学等价（符号梯度步、`ε/10` 步长、`x±ε` 投影、POP 首段 8192 采样点 / ESP 整段）。
- 新增 `app/adapters/pop.py` 与 `POP/_smoke_official.py`、`POP/pop_coqui_smoke.py`。
- 修复 `POP/vits/monotonic_align/__init__.py`：Cython 扩展不可用时回退到等价的纯 NumPy 对齐，避免本机缺编译环境导致导入失败（POP/ESP 梯度路径不经过对齐模块）。
- 复核发现（已写入验收清单）：官方 `configs` 写 24 kHz / 50 说话人 / `gin=256`，与实际权重（22.05 kHz 单说话人、无 `emb_g`）不符；官方 SGD 每步重赋 `p_wav`，实际等价于符号梯度步。

**AWARE**

- 新增 `app/adapters/aware.py`：统一 16 kHz，调用 `aware.service` 的嵌入/检测函数，每个任务把冻结检测器的 `state_dict`（约 7 MB）保存为 `detector.pt`，验证时重建并盲检。
- 新增 `aware/quick_test.py`、`aware/robust_test.py`：原始音频对照、MP3-128 与 8 kHz 重采样往返等离线测试。
- 与本组平台适配相关的 AWARE 源码（`aware/src/`）随基线一起保留；检测器为随机初始化后冻结，无预训练权重。

**统一服务（`app/`）**

- 三个适配器注册在 `server.py` 的 `ADAPTERS`，共用 `GPU_LOCK`，同一时刻只有一个方法占用显卡；任务目录 24 小时自动清理；单文件上传上限 20 MB。
- 本提交新增标准前端契约接口与 CORS：`POST /api/process/{method}`（同步 multipart：`audio` 文件 + `method_id` + `parameters` JSON 字符串）返回 `{message, artifacts}`，其中音频 artifact 指向 `/api/jobs/{job_id}/audio/watermarked`，JSON 报告 artifact 指向 `/api/jobs/{job_id}/report`；失败统一返回 HTTP 非 2xx + `{"error": "..."}`。
- 原有 `/api/protect`、`/api/verify` 等平台接口行为不变。

## 标准前端接口摘要

| 项目 | 说明 |
| --- | --- |
| 请求 | `POST http://127.0.0.1:8000/api/process/{melshield\|pop\|aware}`，`multipart/form-data` |
| 字段 | `audio`（文件，wav/mp3/m4a/flac/ogg，≤20 MB）、`method_id`（方法配置 ID，可为 `group_xx_melshield` 等，需以接口名结尾）、`parameters`（JSON 字符串） |
| 成功响应 | `200 {"message": "...", "artifacts": [{"kind":"audio",...},{"kind":"json",...}]}`；`url` 为基于请求主机的绝对地址 |
| 失败响应 | `400/404/413/500/503 {"error": "用户可理解的错误说明"}` |
| 跨域 | `CORSMiddleware` 允许任意来源、`GET/POST/OPTIONS`；前端请求不带凭据（`credentials: "omit"`） |
| 同步模型 | 单次请求内完成推理（约 5–30 秒，AWARE 较慢）；前端取消请求只中断浏览器等待，服务端线程会继续完成当前推理 |

## 本地自测

算法服务测试（适配器打桩，不占用 GPU；在仓库根目录执行）：

```bash
cd algorithms/app
python -m pytest tests
```

当前记录：12 passed。
