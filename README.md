# 第 a083 组：LPC 语音说话人匿名化

## 1. 小组与项目
- 组号：a083；选题：LPC 语音说话人匿名化（主动防御）
- 方法 ID：`group_a083_lpc_anonymization`
- Fork：https://github.com/lucienhugo/algorithm_research_frontend
- 提交分支：`group_a083_lpc_anonymization`
- 成员与分工：

| 姓名 | GitHub 用户名 | 分工 |
|---|---|---|
| 罗浩 | [lucienhugo](https://github.com/lucienhugo) | 前端接入与适配器、云端测试、论文解读、评估指标、推送 GitHub、实验报告 |
| 王雪霏 | 未使用 GitHub | 论文方法研究、算法与脚本实现、实验报告 |

本项目用于在语音被发布或存入对话分析系统之前做说话人匿名化。处理的是 WAV 等音频文件，输出一段听起来不再是原说话人、但内容仍可听辨的语音。纯信号处理，CPU 即可运行。

## 2. 论文与代码来源
- 论文：Jule Pohlhausen, Francesco Nespoli, Jörg Bitzer. *Enhancing Speech Privacy with LPC Modifications*. SPSC 2024. https://www.isca-archive.org/spsc_2024/pohlhausen24_spsc.html
- baseline / 第三方代码：无，按论文自行实现
- 本组算法仓库（独立仓库）：https://github.com/lucienhugo/lpc_anonymization
- 对应版本：标签 `v1.0.0` https://github.com/lucienhugo/lpc_anonymization/tree/v1.0.0
- 许可证：算法代码为本组自行实现，仓库暂未添加 LICENSE 文件

## 3. 本组实现内容
实现位置在算法仓库 `src/anonymization/` 与根目录（[v1.0.0](https://github.com/lucienhugo/lpc_anonymization/tree/v1.0.0)）。

| 功能 | 状态 | 实现位置 | 验证方式 |
|---|---|---|---|
| 麦卡丹（极点角度 θ→θ^m） | 已完成 | `mcadams.py` | 组员 ASR/ASV 评估 |
| 极点量化（角度/半径低比特） | 已完成 | `quantize.py` | 同上 |
| 残差替换（噪声/脉冲串） | 已完成 | `residual.py` | 同上 |
| 极点随机扰动 | 已完成 | `pole_noise.py` | 同上 |
| HTTP 适配器 `/process`、`/health` | 已完成 | `server.py` | 第 8 节 |
| 评估（WER、说话人相似度） | 已完成 | `eval/evaluate.py` | 组员机器结果 |
| Gradio 演示、语谱图、报告脚本 | 已完成 | `app/`、`scripts/` | 组员运行 |
| 浏览器内解码 mp3/m4a | 未完成 | — | 前端仅接受 WAV/FLAC/OGG |

本组改动：算法部分为论文复现；为平台新增 `server.py`（把网页参数转给各方法，输出 base64 WAV）和两份依赖文件。参考值（组员机器，非本提交环境实测）：麦卡丹 m=0.8 时 WER 约 0.722，说话人余弦相似度约 0.47。

## 4. 输入、输出与参数
输入 `input_file`：音频文件，WAV/FLAC/OGG，≤20 MB，多声道取平均。
| 参数 | 类型 | 默认值 | 作用 |
|---|---|---|---|
| method | 选择 | mcadams | 选用方法 |
| mc_coeff | 数值 | 0.8 | 麦卡丹指数（仅 mcadams） |
| a_bits / r_bits | 整数 | 3 / 2 | 角度/半径量化位数（仅 quantize） |
| residual_mode | 选择 | noise | noise 或 pulse（仅 residual） |
| snr_db | 数值 | 0 | 噪声信噪比 dB（仅 residual/noise） |
| pulse_freq | 数值 | 150 | 脉冲基频 Hz（仅 residual/pulse） |
| angle_max / radius_max | 数值 | 0.3 / 0.05 | 极点最大偏移（仅 pole_noise） |
| seed | 整数 | 42 | 随机种子 |

取值范围以[配置文件](https://github.com/lucienhugo/algorithm_research_frontend/blob/group_a083_lpc_anonymization/public/methods/group_a083_lpc_anonymization.json)为准。
输出 `outputs[0]`：`kind=audio`，`src`/`url` 为 `data:audio/wav;base64,...`（PCM_16），`filename`、`label`；`meta` 含 method、sample_rate、seconds、elapsed_s、parameters。

## 5. 环境与安装
已验证环境：Windows-11-10.0.26300-SP0；Python 3.13.7；Node.js v22.19.0；无 GPU 要求。
- 算法依赖：[requirements-server.txt](https://github.com/lucienhugo/lpc_anonymization/blob/v1.0.0/requirements-server.txt)（仅接口）、`requirements.txt`（含评估与演示）
- 前端依赖：`package.json`
- 权重：评估脚本首次运行由 SpeechBrain 下载到 `~/.cache/speechbrain_models`，不入库

## 6. 启动与运行
1. 启动算法服务（算法仓库根目录）：`python -m pip install -r requirements-server.txt`，然后 `python -m uvicorn server:app --host 127.0.0.1 --port 8000`；访问 http://127.0.0.1:8000/health 应返回 `{"ok":true}`。
2. 启动前端（本仓库根目录）：`npm install`，`npm run dev`，打开 http://127.0.0.1:5173/#/methods/group_a083_lpc_anonymization
3. 首次运行：在样例区选原始语音填入，参数保持默认（麦卡丹 m=0.8，seed=42），点运行。页面把 `input_file` 与 `parameters`（JSON 字符串）POST 到 http://127.0.0.1:8000/process，数秒内返回“匿名化语音”，可试听、下载。服务未启动会连接失败，回到第 1 步。
4. 清理：结果只在浏览器内，刷新即清除，服务端不落盘；Ctrl+C 关闭服务。
- 不启动前端的离线运行：`python src/anonymization/mcadams.py --help`，全部方式见[算法仓库 README](https://github.com/lucienhugo/lpc_anonymization/blob/v1.0.0/README.md)。

## 7. 样例与实际结果
| 项目 | 文件 | 参数 |
|---|---|---|
| 输入（TTS 英文测试句） | [sample.wav](https://github.com/lucienhugo/algorithm_research_frontend/blob/group_a083_lpc_anonymization/public/samples/group_a083_lpc_anonymization/sample.wav?raw=true) | — |
| 输出（匿名化） | [sample_mcadams.wav](https://github.com/lucienhugo/algorithm_research_frontend/blob/group_a083_lpc_anonymization/public/samples/group_a083_lpc_anonymization/sample_mcadams.wav?raw=true) | mcadams，mc_coeff 0.8，seed 42 |

观察重点：内容仍可听辨，音色与原说话人不同。该输出由组员用算法仓库生成。

## 8. 验证与已知限制
- 接口：`/health` 返回 `{"ok":true}`；`/process` 解析 `input_file` 与 `parameters` JSON，参数名与配置文件一致（代码核对；本提交环境未实测）。
- `npm test`、`npm run build`、浏览器实测：未执行。
已知限制：
- 仅 WAV/FLAC/OGG，mp3/m4a 返回 400；上限 20 MB。
- 匿名化不可逆；在掌握原模型的 semi-informed 攻击下不保证不可逆。
- 评估数值随 SpeechBrain 模型版本变化。
- 服务同步计算、单进程、无队列；数秒音频 CPU 耗时数秒。
- 取消：前端只中断等待，服务端该次计算会跑完，结果丢弃，不写磁盘。

## 9. 附加文档
- [算法仓库 README（安装、全部运行方式、复现说明）](https://github.com/lucienhugo/lpc_anonymization/blob/v1.0.0/README.md)
- [成果说明.md](https://github.com/lucienhugo/lpc_anonymization/blob/v1.0.0/成果说明.md)、[实验报告.docx](https://github.com/lucienhugo/lpc_anonymization/blob/v1.0.0/实验报告.docx)
- [平台原始说明](https://github.com/lym-lab/algorithm_research_frontend/blob/main/README.md)
