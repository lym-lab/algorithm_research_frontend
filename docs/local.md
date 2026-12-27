# 本地推理与接口

[项目首页](../README.md) · [模型包](../README.md#模型下载) · [跨模态水印服务](../algorithms/t005/README.md#本地服务)

以下命令从仓库根目录开始。前端和两个推理服务分别启动，按需运行对应的服务。

## 前端

前端基于[课程平台](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)开发。

在仓库根目录执行。开发服务器默认地址为 [http://127.0.0.1:5173](http://127.0.0.1:5173/#/methods/n019)，实际端口以 Vite 输出为准。

```bash
npm install --no-package-lock
npm run dev
```

“试听”和“方法介绍”使用仓库内的音频与元数据。“处理录音”需要启动推理服务。本地开发时，页面默认连接 `http://127.0.0.1:8178`。其他地址可通过 `VITE_DU_API` 指定，例如 `VITE_DU_API=http://localhost:8178 npm run dev`。

## 语音匿名化服务

### 推理模型

[模型包](../README.md#模型下载)与源码分开发放。没有配套模型时，可直接试听静态样例，或按[训练与导出](../algorithms/n019/README.md#训练与导出)生成自己的模型。配套的 `models/` 与根目录的 `package.json` 同级。推理使用 CPU，无需训练语料。文件校验值见[模型清单](../algorithms/n019/service/n019_service/du_hashes.json)和[样例记录](../public/samples/n019/studio.json)。

```text
models/
├── base/
│   ├── hubert/
│   │   ├── config.json
│   │   ├── preprocessor_config.json
│   │   └── pytorch_model.bin
│   └── kmeans_k200.npz
└── du/
    ├── pred_duration.pt
    ├── nt_duration.pt
    ├── ecapa_duration.pt
    ├── nt_vocoder.pt
    ├── ecapa_vocoder.pt
    ├── nt_target_bank.npz
    └── ecapa_target_bank.npz
```

### 本地服务（Linux 或 WSL）

在仓库根目录另开终端。以下命令适用于 Linux 或 WSL，使用 Python 3.11 和 CPU 版 PyTorch。

```bash
MODEL_ROOT="$PWD/models"
cd algorithms/n019
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r service/requirements.txt -e .
export N019_ASSETS="$MODEL_ROOT/base"
export N019_DU_ASSETS="$MODEL_ROOT/du"
bash start.sh
```

### Windows PowerShell

```powershell
$models = (Resolve-Path .\models).Path
Set-Location .\algorithms\n019
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r service/requirements.txt -e .
$env:PYTHONPATH = "$PWD\src;$PWD\service"
$env:N019_HUBERT_MODEL = "$models\base\hubert"
$env:N019_CODEBOOK = "$models\base\kmeans_k200.npz"
$env:N019_DU_ASSETS = "$models\du"
$env:N019_DEVICE = "cpu"
$env:N019_BIND_HOST = "127.0.0.1"
$env:N019_BIND_PORT = "8178"
$env:N019_PUBLIC_BASE_URL = "http://127.0.0.1:8178"
$env:N019_RESULTS_DIR = "$HOME\.local\share\n019\results"
& $python -m n019_service
```

服务启动后，[健康检查](http://127.0.0.1:8178/health)返回 `ready: true`，`model.scenarios` 列出八个场景。“处理录音”页支持上传 WAV、FLAC，也可以直接使用示例录音。处理结果包括匿名语音和 JSON 报告。

## HTTP 接口

`POST /process` 接收 `multipart/form-data`。`input_file` 为单个音频文件，时长 1 至 30 秒，最大 20 MiB。`method_id` 固定为 `n019`。`parameters` 为 JSON 字符串，传入 `{}` 使用默认值。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `scenario` | `DU-orig-nt` | 上表中的八种组合之一 |
| `seed` | `42` | 0 至 2147483647 的整数。与输入文件摘要及固定的抽样标识共同决定候选顺序，切换场景不会改变候选人 |
| `candidates` | `1` | 可取 1、2、4。只有 `DU-nt-*` 和 `DU-ecapa-*` 支持多候选 |

以下请求使用[原始录音](../public/samples/n019/input.wav)和四候选配置。在仓库根目录执行。

```bash
mkdir -p demo
curl -fsS http://127.0.0.1:8178/process \
  -F 'input_file=@public/samples/n019/input.wav;type=audio/wav' \
  -F 'method_id=n019' \
  -F 'parameters={"scenario":"DU-ecapa-nt","seed":42,"candidates":4}' \
  -o demo/response.json
```

响应中的 `artifacts` 列出 `anonymized.wav` 和 `report.json` 的下载地址。前者是 16 kHz 单声道语音，后者记录所选目标、输入输出时长、模型指纹和候选帧数。本例的 `target_speaker` 为 `3196`，`selection.selected_index` 为 `2`，输出时长为 14.36 秒。

### 下载结果并校验音频

```bash
python3 - <<'PY'
import hashlib, json, urllib.request
from pathlib import Path

out = Path("demo")
response = json.loads((out / "response.json").read_text(encoding="utf-8"))
for item in response["artifacts"]:
    name = {"audio": "anonymized.wav", "json": "report.json"}[item["kind"]]
    with urllib.request.urlopen(item["url"], timeout=30) as stream:
        (out / name).write_bytes(stream.read())
report = json.loads((out / "report.json").read_text(encoding="utf-8"))
assert hashlib.sha256((out / "anonymized.wav").read_bytes()).hexdigest() == report["output"]["sha256"]
print(report["target_speaker"], report["output"]["duration_seconds"], report["selection"])
PY
```

本地服务串行处理请求。输入在处理后删除，结果默认存放在 `~/.local/share/n019/results/<任务ID>/`，保留 24 小时后按小时清理。浏览器取消等待时，服务端可能仍在处理。下载到 `demo/` 的副本由本地用户管理。

[课程平台配置](../public/methods/n019.json)中的 `adapter.endpoint` 指向公网服务 `http://139.9.39.125/process`。工作台可通过 `VITE_DU_API` 连接其他实例，并从健康接口读取服务实际使用的方法 ID。[公网健康接口](http://139.9.39.125/health)返回八个可用场景。公网服务使用 HTTP，仅适合已获授权的非敏感录音。处理后的语音仍可能保留口音和节奏等身份线索。

## 跨模态水印服务

按[环境与权重](../algorithms/t005/README.md#环境与权重)安装依赖并激活虚拟环境。服务在 `algorithms/t005/` 目录中启动。

```bash
python -m uvicorn service:app --host 127.0.0.1 --port 8765 --workers 1
```

### 命令行样例

在新终端中从仓库根目录执行，使用同一虚拟环境。

```bash
cd algorithms/t005
python watermark.py embed ../../public/samples/t005_embed/source.mp4 marked --codec web
python watermark.py recover ../../public/samples/t005_recover/changed.mp4 restored
```

运行以上命令需要[安装依赖并放置权重](../algorithms/t005/README.md#环境与权重)。将第二条 Python 命令的输入改为 `marked/protected.mp4` 可检查未替换音轨的对照结果。

## 常见问题

| 现象 | 检查项 |
|---|---|
| 试听正常，处理录音显示服务未连接 | 访问 [本机健康接口](http://127.0.0.1:8178/health)，核对服务端口及前端 `VITE_DU_API`。HTTPS 页面可能拦截 HTTP 请求 |
| 提示模型哈希不匹配 | 检查权重是否放在同一版本的目录下。自训模型使用自己的 `manifest.json` |
| 接口返回 422 | 核对文件类型、时长、三个表单字段及 `candidates` 与场景的组合 |
| 测试语音不足 1,934 条 | 核对三份原始 `wav.scp`、录音路径和合并清单。官方元数据压缩包中没有 WAV |
| 没有 S 结果 | 检查 LS360 对齐、匿名化输出行数、攻击器训练是否结束，以及两个分区的实验后缀是否相同 |
