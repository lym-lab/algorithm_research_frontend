# A095 浏览器人工验收

**状态（2026-12-16；2026-12-22 更新样例）：自动化验收已通过（两次真实 CPU 推理、7 条错误路径、健康检查与预览资源全部符合预期，原始证据见 `work/evidence/acceptance_20261216/` 与 §2b）；2026-12-22 展示样例已替换为 LibriSpeech CC BY 4.0 女声并真实重跑（job `9d02acef0b67`）；§3–§7 的浏览器人工点击与试听项仍为 PENDING，需要用户完成。**

本文件用于课程平台的人工点击验收。自动化部分已由平台测试、真实
`runAlgorithm()` 脚本与 FastAPI 行为测试覆盖；本文件只列浏览器中必须由人确认的
项目。验收前请先阅读 `METHOD_DISPLAY_AUDIT.md` 的身份与文案边界。

## 1. 验收环境（2026-12-16 重启，仅回环）

| 项 | 值 |
| --- | --- |
| 算法服务 | `http://127.0.0.1:8000`（FastAPI，CPU 单 worker，pid 9106） |
| 前端预览 | `http://127.0.0.1:4174`（`vite preview`，构建产物 `dist/`，pid 9108） |
| 方法页 | `http://127.0.0.1:4174/#/methods/a095_voice_anonymization` |
| 远程访问 | Windows 浏览器经 SSH 隧道访问两个回环端口 |
| 隧道命令 | `ssh -L 4174:127.0.0.1:4174 -L 8000:127.0.0.1:8000 root@<ECS_IP>` |
| 依赖 | Node.js 22、ffmpeg、`.venv`、官方权重与 HF 缓存 |

启动命令：

```bash
# 终端 1：算法服务
cd algorithms/a095/platform/service
./start.sh
curl -s http://127.0.0.1:8000/healthz

# 终端 2：前端预览
cd <本仓库根目录>
npm run preview -- --host 127.0.0.1 --port 4174
```

若机器重启或进程消失，按上述命令重启。`dist/` 已构建且与当前 `public/methods`
和样例逐字节一致；若修改过方法 JSON 或 endpoint，必须重新 `npm run build`。

## 2. 验收前自动预检（建议）

```bash
cd algorithms/a095
curl -s http://127.0.0.1:8000/healthz | python3 -m json.tool
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:4174/
curl -s -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:4174/methods/a095_voice_anonymization.json
curl -s -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:4174/samples/a095_voice_anonymization/input.wav
```

期望：`/healthz` 为 `ok=true`、`problems=[]`；其余为 200。

## 2b. 2026-12-16 自动化验收记录（不替代 §3–§7 人工项）

原始产物与校验和：`work/evidence/acceptance_20261216/`（README、`checksums.sha256`、两次真实推理的 `anonymized.wav` / `metrics.json`、`verification.json`、`api_error_paths_and_assets.json`）。

| 项 | 结果 |
| --- | --- |
| 真实推理 A（`frontend-verification/`） | job `67935338a474`，4 秒男声 `source_male_4s.wav`、`smooth21`、30 步；CAM++ **0.242729**；输出 22050 Hz / 4.574 s（201,772 B）；队列 0 s、推理 94.54 s、指标 3.22 s、总 97.76 s |
| 真实推理 B（`e2e-smooth21/`） | job `0d50cd3bcd8a`；HTTP 200、请求墙钟 84.47 s；CAM++ **0.342597**；输出 4.493 s（198,188 B）；推理 79.26 s、指标 3.28 s、总 82.54 s；`verification.json` 记录 2 个产物 URL |
| 随机性说明 | 两次输出时长/CAM++ 不同（AR 与扩散采样未固定种子），属已知行为，不是回归 |
| 错误路径（7 条） | 未知 `method_id` 400；非法 `projection_preset` 400；`diffusion_steps=99` 400；6 秒音频 422；0.2 秒音频 422（提示至少 0.8 秒）；11 MB 文件 413；`.txt` 415——均为可读中文，无 traceback |
| 健康与预览资源 | `/healthz`、`/api/jobs` 200；预览 `/`、`/methods/index.json`、方法 JSON（4,018 B）、样例 input（128,044 B）/ output（289,324 B）/ metrics（1,457 B）全部 200 |
| 覆盖边界 | 不含浏览器页面渲染、点击、试听、下载按钮与前端错误提示展示——这些仍按下文 §3–§7 人工验收 |

## 3. 方法页与样例

打开方法页，逐项确认：

1. 页面标题为 **“A095 语音匿名化（Projected CFG）”**，方法 ID
   `a095_voice_anonymization`，分类“主动防御”。
2. 方法说明写明：官方仓库链接、Seed-VC V2 两阶段管线、Smooth-21 预设、
   免训练、服务端固定 AR 参考、CPU 单任务顺序处理（当前 8 vCPU 实例 4 秒输入
   约 85–115 秒；旧 3.6 GB 实例约 6 分钟）、CAM++ 只是客观相似度。
3. 参数区包含：投影预设（默认 `smooth21`）、扩散步数（默认 30）、两个可选 CFG
   系数；默认值与官方预设一致。
4. 样例区可播放“LibriSpeech 女声（4.005 秒）”和“匿名化输出（真实推理）”，并显示
   CAM++ 约 0.129（2026-12-22 当前样例，输出 7.129 秒；历史 2026-12-16 男声样例为
   CAM++ 0.276、输出 6.56 秒，仅作历史记录）。同输入多次运行输出时长与内容不同
   （随机种子未固定），不逐字节一致，不是回归。
5. 页面上没有任何“训练”“微调”“论文数值完全复现”或“稳健隐私提升”的表述。

## 4. 真实推理（1–5 秒自备音频）

> 请使用你有权处理的语音；不要上传他人隐私录音。

1. 上传 1–5 秒 WAV/MP3（可先用 `public/samples/a095_voice_anonymization/input.wav`）。
2. 选择 `Smooth-21`、30 步；两个 CFG 系数留空。
3. 点击“开始处理”。CPU 单任务，当前 8 vCPU 实例 4 秒约 1.5–2 分钟（旧 3.6 GB 实例
   约 6 分钟）；页面应显示真实等待时间，不得出现模拟进度或提前返回。
4. 成功后确认：
   - 结果标题/消息包含本次实际预设（Smooth-21）、CAM++ 相似度、输出时长与耗时；
   - 可试听、下载 `anonymized.wav`（22050 Hz，单声道）；
   - 可下载 `metrics.json`，其中含参数、有效配置、CAM++、音频统计与耗时；
   - 相似度是本次真实值，不应与样例 0.129 完全相同。
5. 记录：job 结果中的 CAM++、输入/输出时长、推理秒数、总秒数。

## 5. 失败与边界路径

以下路径不产生有效推理或很快失败，适合人工抽查：

| 操作 | 期望 |
| --- | --- |
| 上传 >5 秒音频 | 422，提示时长超限 |
| 上传 >10 MB 文件 | 413，提示文件过大 |
| 上传非音频（如 `.txt`） | 415，提示类型不支持 |
| 上传 0.5 秒音频 | 422，提示太短 |
| 推理中关闭页面/隧道 | 服务在约 2 秒内取消任务并终止子进程；`GET /api/jobs/<id>` 显示 `cancelled` |
| 同时提交第二个请求（第一个仍在跑） | 第二个进入 1 个等待位；第三个返回 429 |

注意：并发/取消测试会真实终止推理，请单独安排，不要与正式演示同时进行。

## 6. 身份与结论核对

| 检查 | 期望 |
| --- | --- |
| 方法名称 | “A095 语音匿名化（Projected CFG）”，不是 MaskNet、不是 A045 |
| 权重来源 | 官方 Seed-VC V2/A095 预训练权重；页面不声称使用自训练权重 |
| 算法身份 | 官方 Seed-VC V2 + A095 Projected CFG；本项目只做 CPU 适配与服务封装 |
| 样例来源 | 真实 CPU 推理；当前样例 CAM++ 0.129394（job `9d02acef0b67`，2026-12-22）；历史样例 0.276 / 旧服务 E2E 0.324（随机性差异） |
| 实验结论 | CAM++ 有小幅显著改善、ECAPA 不复现、WER 略差、投影项无预期增益、削波控制无收益 |
| 禁止表述 | “论文完全复现”“隐私稳健提升”“训练了模型”“与官方数值一致” |

## 7. 记录表

| 项 | 结果 | 备注 |
| --- | --- | --- |
| 方法页可打开、标题正确 | PASS / FAIL | |
| 方法 JSON、样例 WAV 可访问 | PASS / FAIL | |
| 样例可播放 | PASS / FAIL | |
| 自备音频真实推理成功 | PASS / FAIL | job id：____ |
| CAM++、时长、耗时与 metrics.json 一致 | PASS / FAIL | 数值：____ |
| WAV/JSON 可下载 | PASS / FAIL | |
| 超长/超大/非音频/过短错误提示 | PASS / FAIL | |
| 取消后任务终止、无残留进程 | PASS / FAIL | |
| 页面无夸大/错误身份表述 | PASS / FAIL | |

验收人：__________　日期：__________　环境：__________

## 8. 已知限制

- 本机无浏览器，Playwright/Chromium 安装被运行策略拒绝，因此未做自动化点击截图；
  本文件是人工验收清单。
- CPU 推理慢，当前 8 vCPU 实例 4 秒输入约 85–115 秒（旧 3.6 GB 实例约 6 分钟）；
  服务队列只有 1 个等待位。
- 输出时长可能长于输入（AR 采样导致），属已知行为。
- 服务无内置鉴权；不要将 8000/4174 直接暴露到公网。
- 任务查询仅保存在内存；服务重启后旧任务无法通过 API 查询，文件保留 24 小时。