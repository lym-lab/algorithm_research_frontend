# A088 语音匿名化运行说明

这是 FACodec 自主改版的同步 HTTP 推理服务，支持来源残差直通（`d2000`）及双供体加噪残差预测（`two`）。它不是 EASY 作者官方实现，也不会将历史样例伪装成本次上传文件的处理结果。

从仓库根目录启动：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r algorithms/group_a088_easy/requirements.txt
python algorithms/group_a088_easy/check_assets.py --assets /absolute/path/to/a088-assets
python algorithms/group_a088_easy/server.py --assets /absolute/path/to/a088-assets --output-dir /absolute/path/to/a088-results --device cpu
```

要求 Python 3.11–3.12。CPU 版本不需要 CUDA。使用 CUDA 时需安装与机器驱动匹配的 PyTorch，并将 `--device` 改为 `cuda`；本次平台适配以 Windows CPU 为实测环境，不宣称已经对所有 CUDA 环境验证。

资产必须在仓库外，包含：`encoder.bin`、`decoder.bin`、`D2000.pt`、`pool.pt`；`two` 还需要 `A20000.pt`、`emotion2vec_base.pt`、`emotion-config.yaml`。所有内容受 `weights-manifest.json` 的 SHA256 检查。FACodec 和 emotion2vec 上游链接及许可证见 [第三方说明](THIRD_PARTY.md)。

完整包为 `EASY-A088-weights-v1.zip`，约1.37GB：[百度网盘](https://pan.baidu.com/s/1aykhwXvDG0n7MWvTmM1-Zw)，提取码 `cnam`。ZIP SHA256：`d45c83cffceadb4a510f768b3586784cee9b5d77686d24f89fb6987c3f390d5b`。解压后将 `--assets` 指向直接含7个文件的 `a088-assets/`。**只克隆代码而没有权重不能完成模型推理**，服务不会静默换成其他模型。包内不含训练数据、原生生成器或韵律再生模型。

服务默认 `http://127.0.0.1:8765`，`GET /health` 检查加载状态，`POST /process` 进行实际推理。上传 WAV，字段 `audio`；`method_id=group_a088_easy`；`parameters` 是 JSON 字符串，如 `{"variant":"two","seed":2025}`。成功返回匿名 WAV 及参数报告两个 artifact URL。前端与后端必须同时启动。

```bash
curl -F "audio=@public/samples/group_a088_easy/input.wav" -F "method_id=group_a088_easy" -F 'parameters={"variant":"two","seed":2025}' http://127.0.0.1:8765/process
```

PowerShell 建议使用 `curl.exe`，或直接在平台选择“用样例试一试”。输入限8MB、0.1–30秒、单/双声道WAV，8–96kHz；服务解码、转单声道并重采样到16kHz。种子为0–2147483647整数。伪身份键取解码后的16kHz浮点采样SHA256，因而与历史按语句ID派生的键不同；相同文件、方法和种子在同环境下可重复处理，但不能声称跨硬件逐位相同。

本地单任务串行，忙时返回429；CPU处理时间随音频长度变化，首次 `two` 会额外加载情绪教师。浏览器取消只取消等待，不承诺中止已运行的 PyTorch 推理。原上传文件只在内存中使用，不落盘；结果保留1小时，过期文件由下次请求清理。停止服务后可手动删除本组指定的结果目录。服务不保存 IEMOCAP 说话人向量。

默认允许本机 Vite 5173、5174、4173 端口跨域；其他来源用 `--cors-origins` 显式设置。公网部署需自行配置 HTTPS、访问控制、配额和实际外部 `--public-url`，并更新方法 JSON 的 endpoint；当前提交不提供持续在线公网GPU服务。

## 代码入口

- [推理实现](inference.py)、[模型结构](model_parts.py)、[HTTP适配](server.py)
- [资产校验](check_assets.py)、[资产摘要](weights-manifest.json)
- [真实HTTP集成检查](integration_check.py)，用 `--assets` 和 `--output-dir` 指定外部资源与测试目录
- [原生独立实现](native_easy/easy_repro/)、[历史原生训练说明](native_easy/REPRODUCE.md)
- [最新独立重训对照](evidence/tsdelta_secapa_comparison.json)

`native_easy` 保存原生路线代码与历史说明，平台服务运行的是 FACodec 改版。原生训练说明中的完整教师、数据及评测资源仍需另外准备，本次未重新执行50,000步训练。
