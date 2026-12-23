# A045 浏览器人工验收清单（T602）

**状态：验收环境已于 2026-12-16 重新启动（后端 8100、预览 4173，仅回环）。2026-12-16 已完成自动化验收：五方法真实闭环（推理 + 2 产物 + 四列对照 + 失败路径 + 同进程重放）0 失败、只读预检 51/53，证据见 `evidence/acceptance_20261216/` 与 §10。人工浏览器项（你此前已确认"能播放"至少一项；五方法逐项点击、试听、下载与页面错误提示）仍为 PENDING，需要你完成；演示样例的噪声按 D027 接受，不再替换。**
**更新：2026-12-16。** 本清单只覆盖浏览器里的人工操作与试听；自动化测试与闭环脚本不能代替人耳判断（你的原话）。本文件不改变任何算法、阈值、权重或样例，也不把 N=1 的结果写成统计结论。**2026-11-27 修正：`audio_seal` 页面实际使用 A_T 适配权重，不是官方基座 A；页面文案与报告口径已同步。****2026-11-27 复核发现：历史临时上传的服务端报告 `outputs/web/d1bb2cb643694ad98bd08926dbb859f7/` 已不在磁盘上；因此只读预检中依赖该报告的 2 项为 false（51/53），其余环境项全部通过。历史浏览器确认仍按当时记录保留为 PASS（仅播放链路），不因文件缺失改写为新的推理证据。**

---

## 0. 目前已经确认与仍未确认的事

| 项目 | 状态 | 依据 / 说明 |
|---|---|---|
| AudioSeal（A_T 适配权重）通过浏览器调用**真实模型**，返回 WAV、检测分数、SNR、JSON，可播放、可下载 | **PASS（仅此一项，临时上传；报告文件现已缺失）** | 你在 2026-11-14 的浏览器操作：SNR **29.1624 dB**、A **0.963677**、总耗时 **2.8092 s**。当时服务端报告 `outputs/web/d1bb2cb643694ad98bd08926dbb859f7/report_d1bb2cb6.json` 与数字逐项一致；输入为 4.082 s / 22.05 kHz / 立体声、360,044 B。**2026-11-27 复核：该报告目录已不在磁盘，无法再次核对；不改写为新的推理证据。** |
| 上述上传素材能否作为公开演示 | **不能** | 上传文件名指向第三方素材站（`___________aigei_com.wav`），未核验再分发许可；服务端不保存输入音频，无法复用。该次只证明"浏览器 → 真实模型 → 播放/下载"链路。 |
| 浏览器中**能播放**（至少一项产物） | **PASS（你 2026-11-14 确认）** | 你的原话："能播放但内容有噪声"。未指明具体方法，因此不据此把任何单个方法标 PASS；噪声是已知的合成输入问题（见下一行），不是播放/模型故障。 |
| 五方法用**页面自带演示样例**完成上传、真实推理、原声/水印试听、WAV/JSON 下载 | **PENDING** | 需要你在浏览器逐个方法操作，见 §3–§4。 |
| 五方法失败请求的前端/后端错误提示 | **PENDING（人工）；后端错误码已自动化验证** | 页面人工项见 §6；2026-12-16 自动化已验证 4 条失败路径均返回 HTTP 400 与可读中文（未知方法 ID、参数非 JSON、非 WAV 内容、越界参数），见 §10。 |
| 五方法**真实闭环**（脚本走真实服务：推理、2 产物、四列对照、失败路径、同进程重放） | **PASS（自动化，2026-12-16）** | `a045-frontend/scripts/verify_closed_loop.mjs` 对 5 方法逐一真实调用 `http://127.0.0.1:8100/process`，`checks_failed=0`，每方法耗时 2.57–3.08 s；4 条失败路径均 400；同进程重放字节一致；原始 JSON `evidence/acceptance_20261216/a045_closed_loop.json`。**不覆盖 React 界面渲染与人耳试听。** |
| 只读环境预检（2026-12-16） | **PASS（51/53）** | `evidence/acceptance_20261216/a045_preflight.json`；仅 2 项依赖已缺失历史报告 `outputs/web/d1bb…` 的检查为 false，环境项全部通过。 |
| 用**自备且许可明确**的音频上传一次 | **PENDING（可选，建议）** | 见 §7。不要再用来源不明的 aigei 文件作为公开样例。 |
| 演示样例本身是否清晰 | **已知缺陷，按 D027 接受，不再修复** | 当前 `original.wav` 仍是合成语音状信号，含呼吸噪声（3–8 kHz 能量占比 0.4762、平坦度 0.4542），试听会有沙沙声。你已裁定"暂不替换，先收尾"，T601 关闭；报告中必须把它写成"合成、非人声、含已知噪声"，不得描述为真实人声。 |

---

## 1. 验收环境（本轮预检已通过）

| 项 | 值 |
|---|---|
| ECS | 华为云 CPU 实例 `ecs-743c`，仅回环服务，未开公网端口 |
| 算法服务 | `http://127.0.0.1:8100`，`pipeline_mode=real`，`service_version=0.4.0-stage4`，pid **9105**（2026-12-16 重启） |
| 预览页面 | `http://127.0.0.1:4173`（`vite preview`），pid **9107**（2026-12-16 重启） |
| 浏览器侧 | Windows 浏览器通过 SSH 隧道访问上述两个回环端口 |
| 预检脚本 | `.venv/bin/python scripts/t602_acceptance_preflight.py` |
| 预检证据 | 历史：`evidence/stage6/t602_preflight.json`（2026-11-14，**53/53**）；2026-11-27：`evidence/stage6/t602_preflight_20261127.json`（**51/53**）；2026-12-16：`evidence/acceptance_20261216/a045_preflight.json`（**51/53**）——后两次仅两项依赖已缺失历史报告 `outputs/web/d1bb…` 的检查为 false，环境项全部通过 |

预检实际核对了：`/healthz` 为 real 且列出五个方法；预览首页与 `methods/index.json` 可访问；五份方法 JSON 的 id / endpoint / 样例输入输出正确，且 `dist/methods/*.json` 与 `public/methods/*.json` 逐字节一致（预览构建不是旧的）；六个 WAV 经 HTTP 取回的字节与仓库源文件、`provenance.json` 的 SHA256 全部一致；`Origin: http://127.0.0.1:4173` 的预检为 200 + ACAO，未列源 9999 仍 400。**预检不调用 `/process`、不试听、不判断音质。**

如果机器重启或进程消失，按 `DEPLOYMENT.md` §2 重启：

```bash
cd algorithms/a045
.venv/bin/python -m backend --host 127.0.0.1 --port 8100 --log-level warning

cd <本仓库根目录>
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

隧道（在你自己的机器上执行，`<ECS_IP>` 换成实例地址）：

```bash
ssh -L 4173:127.0.0.1:4173 -L 8100:127.0.0.1:8100 root@<ECS_IP>
```

然后浏览器打开 `http://127.0.0.1:4173/`。

---

## 2. 记录规则

- 状态只用四种：**PASS**（你已亲眼/亲耳确认）、**FAIL**（出现错误或不可播放）、**PENDING**（还没做）、**BLOCKED**（环境原因做不了）。
- 只记录**原始分数**（A / P / SNR / 耗时），不要写"检出/未检出"、TPR、FPR；本服务不使用阈值，单条样例（N=1）也不构成统计量。
- 每个方法至少记录：是否加载样例、原声是否可播、是否开始真实处理、水印 WAV 是否可播、WAV 是否下载成功、JSON 是否可打开、是否试过失败提示。
- 建议同时记录浏览器与系统（例如 Edge/Chrome 版本、Windows 版本）和截图文件名；截图放本地即可，不必提交进 Git。
- 当前五份样例的参考数字见 §5。**它们是"当前合成样例"的实测参考，不是本次验收的通过标准；** 按 D027 不再替换，数字保持现状；若未来重启替换，才会全部重建。

---

## 3. 每个方法都要走的公共步骤

对 `audio_seal`、`perth`、`parallel_ap`、`masknet_at_p`、`patfm` 各做一遍：

1. 从目录页（`/`）进入该方法详情页；确认页面标题、方法说明、团队与版本显示正常，没有空白或报错。
2. 在「输入素材」区点 **「用样例试一试」**；确认输入区出现 `original.wav`，并出现音频播放器。
3. **播放原始音频**：确认能出声、时长约 6 s、进度条可拖动。当前样例会有明显沙沙声（已知缺陷）；记录"能播放但内容有噪声"即可，不要求音质。
4. 检查「方法参数」：默认值应可编辑；`message_bits` 默认 `1010000001000101`；PA-TFM 还应显示 `rho=0.5`、`tonal_offset=0.5`、`smooth_kernel=3`、`power_match_to_parallel` 未勾选。
5. 点 **「开始处理」**；确认出现"算法正在处理素材"和真实等待秒数（不是瞬间假完成）。CPU 上预计每个方法约 **3–4 s**，PA-TFM 可能略长。
6. 处理完成后确认结果区出现：一条完成消息（含 SNR、A、P 原始分数与耗时）+ **2 个产物**：水印后 WAV 与检测结果 JSON。
7. **播放水印后的 WAV**：确认能出声、时长与输入一致（约 6 s）。与第 3 步的原声对比听感；不要因为"听不出差别"或"有差别"就下方法优劣结论，只记录能否播放与主观描述。
8. 点 **「下载结果」** 下载 WAV；在 Windows 本地用播放器再打开一次，确认文件可播、大小约 192 KB（当前样例固定为 6 s/16 kHz/单声道 PCM_16）。
9. 打开 JSON 产物（页面上的"打开结果文件"，或下载后用编辑器/浏览器打开）；确认包含：`scores.selected`、`scores.controls`（clean/A_only/P_only/Parallel 四列）、`objective.snr_db`、`parameters_used`、`caliber`（`thresholds_used=false`、`rates_reported=false`）、输入/输出的 SHA256 与真实任务号。
10. 可选：点「下载参数记录」，确认得到 `<method>_parameters.json`。
11. 建议在每个方法完成后点「清空本页」，再进入下一个方法，避免把上一个结果误认为当前方法的结果。

---

## 4. 五方法逐项记录表

**以下所有单元格当前均为 PENDING。** 你每完成一项，把对应单元格改成 PASS / FAIL 并写一句观察。

| # | 检查项 | audio_seal | perth | parallel_ap | masknet_at_p | patfm |
|---|---|---|---|---|---|---|
| 4.1 | 详情页正常打开、无报错 | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.2 | 「用样例试一试」加载 `original.wav` | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.3 | **原声可播放**（允许有已知噪声） | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.4 | 参数默认值正确、可编辑 | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.5 | 点「开始处理」后出现真实等待（约 3–4 s） | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.6 | 返回 2 个产物（WAV + JSON），无错误 | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.7 | **水印后 WAV 可播放**、时长约 6 s | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.8 | WAV 下载成功、本地可播放 | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.9 | JSON 可打开，含原始分数/四列对照/SNR/口径块 | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.10 | 参数记录 JSON 可下载（可选） | PENDING | PENDING | PENDING | PENDING | PENDING |
| 4.11 | 方法特定提示可见（见 §5） | PENDING | PENDING | PENDING | PENDING | PENDING |

记录区（示例，可复制到你的笔记）：

```text
方法：____________   浏览器/系统：____________   日期：____________
4.1 PASS/FAIL/PENDING  备注：
4.2 ...                备注：
4.3 ...                备注（原声是否有噪声、能否播完）：
4.5 实际等待：____ s   完成消息摘要：
4.6 产物数：____       错误信息（如有）：
4.7 水印 WAV 时长：____ s   主观描述：
4.8 下载文件名/大小：____________
4.9 JSON 中 A=____ P=____ SNR=____ dB；四列是否齐全：是/否
```

---

## 5. 方法特定的预期与限制（验收时不要误读）

当前合成样例上的参考值（来自 `public/samples/a045/provenance.json` 与阶段 4 闭环证据；**替换人声后会重建**）：

| 方法 | 选中列 | 参考 A | 参考 P | 参考 SNR | 验收时必须知道的事 |
|---|---|---|---|---|---|
| audio_seal | A_only | 0.9445 | 0.0002 | 32.20 dB | **使用 A_T 适配权重**（step-600），不是官方基座 A；只有适配 AudioSeal 检测器；`P` 是 PerTh 代理分数，不是独立 PerTh 检测器。 |
| perth | P_only | 0.3373 | 1.0000 | 13.08 dB | `P` 是 `resemble-perth==1.0.1` 隐式模式生成器解码代理，**不是独立检测器**；不要写"PerTh 检出"。 |
| parallel_ap | Parallel | 0.9324 | 1.0000 | 13.03 dB | 直接叠加 A+P（α=1），不是论文的自适应路由；SNR 较低是预期。 |
| masknet_at_p | MaskNet_AT_P | 0.9323 | 1.0000 | 13.03 dB | 历史 `v0.2.0-latent600` 的 `MaskNet(AT,P)` 权重，**不是论文最终 `MaskNet(A,P)`**；本条样例上路由门接近恒开，输出与 Parallel 几乎相同是已知现象，不是这次新出的 bug。 |
| patfm | PA-TFM | 0.3064 | 0.0260 | 29.08 dB | **本项目实现**，8 项常数论文未规定；`rho=0.5` 是预先注册值，不是调参结果；`power_match_to_parallel` 是我方控制项、论文中不存在。A/P 偏低不等于"方法失败"，见 AUDIT A22。 |

通用口径：`scores.controls` 必须同时显示 clean / A_only / P_only / Parallel 四列；`caliber.thresholds_used` 必须为 `false`；出现任何 TPR/FPR/"检出"字样都是错误，应记为 FAIL 并保留截图。

---

## 6. 失败请求与错误提示（PENDING）

至少做下面 3 条；每条记录页面显示的中文提示与是否可继续操作。

| # | 操作 | 预期 | 状态 |
|---|---|---|---|
| 6.1 | 不选文件直接点「开始处理」 | 前端提示"请上传原始音频"之类的可读错误，不发起请求 | PENDING |
| 6.2 | 任一方法把 `message_bits` 改成 15 位或含 `2`（例如 `1010` / `1010000001000102`），点开始 | 后端返回 400，页面显示可读中文（应说明 `message_bits` 必须是 16 位 0/1），不出现 traceback | PENDING |
| 6.3 | 在 PA-TFM 把 `smooth_kernel` 改成偶数 `2`，点开始 | 后端 400，提示只接受 1–9 的奇数；改为 3 后应能正常处理 | PENDING |
| 6.4（可选） | 上传一个短于 0.5 s 的 WAV，或把非 WAV 文件改扩展名上传 | 后端按解码内容拒绝，提示"至少需要 0.5 s"或"无法读取音频文件" | PENDING |
| 6.5（可选） | 处理中按「取消等待」 | 页面显示"已取消等待"，服务端任务由其自身超时/清理机制处理 | PENDING |

做完错误用例后，再跑一次正常方法，确认服务没有被坏请求弄挂（`/healthz` 仍为 `ok`）。

---

## 7. 自备许可音频（可选，建议）

目的：验证真实用户文件路径（采样率/声道转换、长文件名、不同时长）。**只有许可明确的文件才能作为公开样例。** 按 D027，T601 演示替换已关闭，本节只是可选的上传测试，不再用于替换演示样例。

1. 优先使用你或小组成员自己录制的 6–8 s 清晰人声；需要一份书面说明："允许用于课程展示与 GitHub 公开仓库再分发"。
2. 不要使用来源不明的下载音频（包括上次的 aigei 文件）作为公开样例；如果只是本机测试，可以上传，但必须记录"仅本机测试、不公开"。
3. 上传后任选 1–2 个方法跑通，记录：文件名、时长、采样率/声道（页面不显示时以服务端 JSON 的 `input` 为准）、是否成功、WAV/JSON 是否可下载。
4. 若未来重新开启替换任务，请把文件和书面许可放到 `原 ECS 工作区的 uploads/ 目录（未随仓库分发）` 并告诉我；届时按 D025④ 转 16 kHz 单声道、用真实服务重跑五方法、重建 provenance 与页面分数。**不会保留旧输出。**

---

## 8. 验收结束后的动作

- 全部 PASS：告诉我"浏览器验收通过"，我会把本清单的状态、截图文件名（如有）和关键数字整理进 `evidence/stage6/` 与 `PROGRESS.md`，然后转入课程交付物（README、报告、自查清单）或 T603 的后续批准流程。
- 任何 FAIL：把方法名、步骤号、页面原始错误文字、发生时间发给我；我先复现再修，不做未经验证的改动。
- 任何 PENDING：明确写"未做"，不要用自动化结果替代人耳试听。

---

## 9. 本轮明确不做的事

- 不重新训练、不修改权重、不调整阈值、不在样例上调参。
- 不把当前合成样例的分数写成论文结果或统计结论。
- 不开公网端口、不改安全组、不购买资源、不 `git push`。
- 不下载外部音频；T601/T514 替换已按 D027 关闭，演示保持合成样例。

---

## 10. 2026-12-16 自动化验收记录（不能替代 §3–§6 人工项）

本节记录自动化验证的结果，**不改变 §4、§6 的人工 PENDING 状态**。

### 10.1 五方法真实闭环

命令（在服务器执行，调用回环上的真实服务与预览构建）：

```bash
A045_APP_URL=http://127.0.0.1:4173 \
A045_SERVICE_URL=http://127.0.0.1:8100/process \
A045_EVIDENCE=algorithms/a045/evidence/acceptance_20261216/a045_closed_loop.json \
node scripts/verify_closed_loop.mjs
```

原始证据：`evidence/acceptance_20261216/a045_closed_loop.json`（`checks_failed=0`、`problems=[]`、`methods_verified=5`；服务在验证后 `status=ok`、`jobs_completed=30`、`errors=12`、`pipeline_mode=real`）。

| 方法 | 耗时 s | 选中列 A / P | SNR dB | 与公开样例 PCM16 差异 | 首次 task_id → 重放 task_id |
|---|---:|---|---:|---|---|
| audio_seal | 2.590 | 0.9445 / 0.0002 | 32.20 | 18 / 96,000 样本 ±1 LSB | `2f0050dc…` → `e924ef92…` |
| perth | 2.572 | 0.3373 / 1.0000 | 13.08 | 250 / 96,000 样本 ±1 LSB | `1060ed4e…` → `a95ca439…` |
| parallel_ap | 2.595 | 0.9324 / 1.0000 | 13.03 | 247 / 96,000 样本 ±1 LSB | `594132fc…` → `93a1f827…` |
| masknet_at_p | 3.041 | 0.9323 / 1.0000 | 13.03 | 244 / 96,000 样本 ±1 LSB | `2a483719…` → `a0bec156…` |
| patfm | 3.083 | 0.3064 / 0.0260 | 29.08 | 111 / 96,000 样本 ±1 LSB | `964e1c2f…` → `8d41ea31…` |

每次调用均检查：2 个产物（水印 WAV + 结果 JSON）、`scores.controls` 四列齐全（clean / A_only / P_only / Parallel）、`caliber.thresholds_used=false`、`pipeline_mode=real`、输出与输入不同、WAV 格式/采样数/声道与样例一致；同进程重放字节一致（task_id 不同）。

**舍入说明**：输出与仓库内公开样例逐字节比较并非完全相同——不同进程浮点舍入导致 18–250 / 96,000 个 PCM16 样本相差 1 LSB（`max_abs_diff=1`），格式、时长、峰值一致；与 `provenance.json` 中的历史分数相比最大差约 2.3e-5。脚本同时记录 `sha256_equals_public_sample`（false）与 `matches_public_sample_within_1lsb`（true），判定采用"格式一致 + 最大差 ≤1 LSB"，未改写或覆盖历史样例与封存证据。

### 10.2 失败请求（后端错误码）

脚本对真实服务发起 4 条坏请求，全部返回 HTTP 400（不是 500、无 traceback）：

| 场景 | HTTP |
|---|---:|
| 未知方法 ID `a045_ghost` | 400 |
| 参数不是合法 JSON | 400 |
| 非 WAV 内容 | 400 |
| 越界参数（`rho` 超出 0–1） | 400 |

页面侧中文提示仍需按 §6 人工确认。

### 10.3 只读环境预检

`evidence/acceptance_20261216/a045_preflight.json`：53 项检查 51 项为 true；2 项 false 均依赖已缺失的历史报告 `outputs/web/d1bb2cb643694ad98bd08926dbb859f7/`（`confirmed_adhoc_browser_run_is_real_audio_seal`、`confirmed_run_matches_the_user_numbers`），环境项（健康检查、五方法 JSON 与 dist 一致性、6 个样例 WAV 字节与 SHA256、CORS 允许/拒绝）全部通过。

### 10.4 关联测试与校验和（同日复核）

- A045 后端 `unittest discover -s tests`：100 项通过（9 项因需权重跳过）；
- `A045_RUN_REAL_TESTS=1 .venv/bin/python -m unittest tests.test_web_service_real`：9 项通过（60.16 s）；
- `a045-frontend` `npm test`：6 / 6 通过；
- `evidence/bench/checksums.sha256`：289 / 289 通过；`evidence/bench/masknet_final_seal/files.sha256`：145 / 145；`evidence/acceptance_20261216/checksums.sha256` 覆盖本目录两个 JSON。

### 10.5 仍未覆盖

- React 页面的实际渲染、点击、下载按钮与音频试听（本服务器无浏览器）——对应 §3–§4、§6 的人工项；
- HTTPS / 公网访问——本轮仅回环 + SSH 隧道。