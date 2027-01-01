# A086 接口验证与模型复现

[返回成果说明](README.md) · [适配器](algorithms/a086_speaker_anonymization/platform_api.py) · [平台协议](docs/算法接入规范.md)

## 1. 从本分支验证公网服务

以下命令使用 Bash、curl 和 Python 3，从平台仓库根目录运行。只上传仓库内的公开示例。若要验证第 2 节的自建服务，改用 `API=http://127.0.0.1:8780`。返回的地址仅用于本次结果，不要写进方法配置。

```bash
set -e
API=https://123.249.42.150
curl -fsS "$API/health"
result_dir=$(mktemp -d)
curl -fsS --max-time 200 "$API/process" \
  -F 'audio=@public/samples/a086_speaker_anonymization/input.wav' \
  -F 'method_id=a086_speaker_anonymization' \
  --form-string 'parameters={"f0_strategy":"random","seed":42}' \
  -o "$result_dir/result.json"
url=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"][0]["url"])' "$result_dir/result.json")
curl -fsS "$url" -o "$result_dir/anonymous.wav"
python3 -c 'import wave,sys; w=wave.open(sys.argv[1]); print(w.getparams(),w.getnframes()/w.getframerate())' "$result_dir/anonymous.wav"
echo "$result_dir/anonymous.wav"
```

预期为 16 kHz、单声道、每个样本 2 字节、约 6.96 秒。2026-12-31 这次 CPU 实测的[输出](public/samples/a086_speaker_anonymization/output.wav) SHA-256 为 `ab5b118e824ea972112df3ab93ffdb3d3a6e93e952d6af9f5b95c7785c440bc8`。不同硬件或软件版本不保证逐字节相同。参数越界返回 400，结果不存在返回 404，繁忙返回 429，推理失败返回 422，超时返回 504。

## 2. 另行运行模型（可选）

使用 Ubuntu 22.04、Python 3.10、CPU，准备 Git、curl、unzip、python3.10-venv 和 libsndfile1。从平台仓库根目录启动，在其同级目录安装模型。下载约 191 MB 的[推理包](https://github.com/EXIAXXX/speech-recognition-course/releases/tag/a086-course)，无需训练语料。校验失败请停止安装。

```bash
set -e
platform_dir="$PWD"
cd ..
git clone https://github.com/EXIAXXX/speech-recognition-course.git a086-model
cd a086-model
git checkout --detach ddef6bbff3b1477afa9a7e675e5a8bab1a52ad89
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=68' wheel
python -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-build-isolation -e . 'numba==0.60.0' 'llvmlite==0.43.0' 'hyperpyyaml==1.2.3' 'ruamel.yaml<0.19'
curl -fL https://github.com/EXIAXXX/speech-recognition-course/releases/download/a086-course/inference_weights_local.zip -o inference_weights_local.zip
echo '4a526b361150127a8df643f1cec59167c6d63bc6ee7b454d56caecd4c39fb285  inference_weights_local.zip' | sha256sum -c -
unzip -q inference_weights_local.zip -d weights
mkdir -p data/models/ecapa
cp -R weights/ecapa/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 data/models/ecapa/
export VQANON_PROJECT_ROOT="$PWD" PUBLIC_BASE_URL=http://127.0.0.1:8780 PORT=8780
export VQANON_CHECKPOINT="$PWD/weights/model.pt" VQANON_POOL="$PWD/weights/speaker_pool.pt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python "$platform_dir/algorithms/a086_speaker_anonymization/platform_api.py"
```

保持终端运行，在另一个终端按第 1 节验证。按 Ctrl+C 停止自建服务。适配器只监听回环地址。模型校验会更新 `data/models/ecapa/版本号/source.json`，用只读部署时仅需将此记录映射到可写状态文件，权重应保持只读。

## 3. 本次部署与测试范围

云端通过 HTTPS 反向代理公开 `/health`、`/process` 和结果路径 `/files/…/output.wav`，允许跨域请求。独立低权限服务由 systemd 管理，不依赖学生电脑或 SSH 隧道。地址依赖当前 ECS、公网 IP 和证书，停机后在线处理不可用。只需试听时可直接下载本仓库[输入与输出](public/samples/a086_speaker_anonymization/)。

本次已验证真实云端推理、跨域访问、浏览器播放及下载、缺少素材与参数越界的提示，平台 `npm test` 6 项通过且 `npm run build` 成功。上面的新环境安装说明按运行环境和发布包整理，未在另一台干净主机重装验证。
