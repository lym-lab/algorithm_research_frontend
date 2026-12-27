# A076：从 GitHub 下载后的本机验收

请下载或切换到 `group_a076_submission` 分支；`main` 是课程基础平台。
以下流程不依赖华为云服务器是否在线。需要先安装 Node.js 22 LTS 或更新的 LTS、Python 3.10–3.13，以及可访问软件包源的网络。

## Windows PowerShell

在项目根目录打开第一个终端：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r algorithms/a076_audio_watermark/requirements.txt
cd algorithms/a076_audio_watermark
..\..\.venv\Scripts\python.exe server.py
```

保留该终端。在浏览器打开 <http://127.0.0.1:8000/health>，应返回 `status: ok`。

在项目根目录打开第二个终端：

```powershell
npm ci
npm run dev:local
```

打开终端显示的网页地址，选择 A076。`dev:local` 使 A076 调用本机 `http://127.0.0.1:8000/process`，不必修改或上传方法配置。其他课程方法不受影响。
`npm run dev` 保留原来的云端接口配置，仅在需要连接已部署服务时使用。

## Linux / macOS

在项目根目录的第一个终端运行：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r algorithms/a076_audio_watermark/requirements.txt
cd algorithms/a076_audio_watermark
../../.venv/bin/python server.py
```

第二个终端在项目根目录运行 `npm ci` 和 `npm run dev:local`。
部分 Linux 发行版需先安装系统提供的 `python3-venv` 包。

## 网页验证

1. 嵌入：选择 Embed，上传 `public/samples/a076_audio_watermark/original.wav`，将同目录 `watermark.txt` 的内容粘贴到水印文本框；下载生成的音频、密钥和报告。
2. 提取：选择 Extract，原音频上传同一份 `original.wav`，待提取音频上传 `algorithms/a076_audio_watermark/crop_samples/T04_middle_10s.wav`。
3. 配套密钥使用 `public/samples/a076_audio_watermark/key.txt` 的内容；参考水印使用同目录的 `watermark.txt`。这组密钥对应仓库样例，不对应其他新生成的音频。
4. 检查报告是否恢复 4096 位、水印比较错误数是否为 0，并检查结果文件可下载。

上传格式为 44.1 kHz、16-bit、单声道 PCM WAV。密钥和参考水印是二进制文本，不是模型权重；主项目无需 `.pt` 文件、GPU、ffmpeg 或拓展实验的外部素材。

## 自动验收

在项目根目录运行前端检查：

```sh
npm test
npm run build
```

Windows PowerShell 中运行后端检查：

```powershell
cd algorithms/a076_audio_watermark
..\..\.venv\Scripts\python.exe -m unittest test_server.py
..\..\.venv\Scripts\python.exe verify.py
```

Linux / macOS 将 Python 命令替换为 `../../.venv/bin/python`。
`verify.py` 自动准备缺失的演示文件，验证最终六组样例、已有回归样例及本机 HTTP 嵌入、提取和下载，最后输出 `All checks passed`。它使用临时端口，不要求手动先启动服务器。
生成的 `verification.json` 是本次运行记录，耗时依赖机器，不要求与历史记录完全一致。

六组最终音频的字节一致性检查（项目根目录）：

```powershell
py algorithms/a076_audio_watermark/crop_samples/make_crops.py
```

`results/experiment_results.csv` 中 T02/T03 为早期保留 25 秒的记录；最终报告使用 `crop_samples/` 和 `website_tests/` 中保留 20 秒的 T02/T03，两批记录不可混用。

## 常见问题

- 页面打开但处理超时：确认使用 `npm run dev:local`，且第一个终端的本机服务仍运行。
- 缺少 NumPy：确认使用上面创建的虚拟环境 Python 安装及运行，避免 `py`、`python` 指向不同解释器。
- 8000 端口被占用：停止已有 A076 服务后重试。自定义端口时需同时设置后端 `PORT`、`PUBLIC_BASE_URL` 和前端 `VITE_A076_API_URL`，使处理与下载地址一致。
- 从 ZIP 下载：先完整解压，再在包含 `package.json` 的目录运行；不要直接双击 `index.html`。
- HTTPS 页面调用 HTTP API：使用上述本机 HTTP 页面进行验收；正式 HTTPS 部署还需配置 HTTPS API。

GitHub Actions 的 `A076 clean checkout` 在 Windows / Ubuntu 上执行主项目安装、构建和功能验证。是否通过应以对应提交的 Actions 页面为准；本机通过不代表远端流水线已经通过。

最近一次本机完整检查见 [2026-12-25 验收记录](A076_RUN_VERIFICATION.md)。
