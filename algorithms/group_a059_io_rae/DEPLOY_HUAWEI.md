# 华为云 ECS 部署与验收

当前已在本地通过 HTTP 和浏览器验证。实际 ECS、学校账号和代金券抵扣状态仍待核对。本流程采用仅在云主机回环地址监听的服务，通过 SSH 隧道现场演示。如果老师要求助教直接打开公网链接，按课程的身份验证和 HTTPS 要求另配接入层，并重新验收。

## 选择和准备 ECS

使用已有可用的 Linux ECS。需要新建资源时，先按课程账号的代金券说明确认 ECS、区域、有效期和计费模式。普通 CPU 即可运行手动选区、静音和恢复。自动定位也能用 CPU，具体响应时间要在租用规格上重测。测试样例是合成语音，建议用它先完成演示。

下面以已安装 Python 3.12 的 Ubuntu 24.04 镜像和普通登录账户 `ubuntu` 举例。将 `ECS_IP` 换成实际 IP，并采用该账户配置的 SSH 密钥。安全组只需允许演示者公网 IP 来源的 TCP 22。应用端口 8765 只在云主机回环地址上监听。[华为云安全组示例](https://support.huaweicloud.com/usermanual-ecs/zh-cn_topic_0140323152.html) · [华为云代金券限制](https://support.huaweicloud.com/usermanual-billing/coupon_topic_00000008.html)

## 上传并启动服务

在本机的压缩包目录上传源码，随后登录已有 ECS。

```powershell
scp .\IO-RAE-course-phase6.zip ubuntu@ECS_IP:~/
ssh ubuntu@ECS_IP
```

在 ECS 的 SSH 窗口中执行。若系统缺少 `venv`，在 Ubuntu 上先为系统 Python 安装 `python3-venv`。

```bash
python3 -m zipfile -e ~/IO-RAE-course-phase6.zip ~/audio-privacy-phase6
cd ~/audio-privacy-phase6
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python web_app.py --port 8765
```

上述命令以前台方式运行服务，保留该 SSH 窗口。服务退出后需重新运行最后一条命令。服务端复用原来的音频处理模块。浏览器用一个请求发原始 WAV 与区间，后端返回保护 WAV 和恢复包，再用第二个请求验证口令并恢复。网页输入为 16 位单声道或双声道 PCM WAV，最大 8 MiB。

### 可选的英文短语定位

在 ECS 上安装 ASR 依赖并下载固定版本的 Whisper 模型。之后以 `--model-dir` 重新启动服务，网页会出现短语定位框。基础部署通过后再加此项。

```bash
.venv/bin/python -m pip install -r requirements-asr.txt
.venv/bin/python -c 'from faster_whisper.utils import download_model; from evaluate_asr import MODEL_REVISION; print(download_model("tiny.en", output_dir="models/tiny.en", revision=MODEL_REVISION))'
.venv/bin/python web_app.py --port 8765 --model-dir models/tiny.en
```

## 从本机验收

另开本机 PowerShell，建立隧道并保持窗口开启。浏览器打开 `http://127.0.0.1:8765`。如果本机 8765 已有程序占用，把 `-L` 左侧的本机端口换成 18765，同时换浏览器地址和测试参数。[OpenSSH 本地端口转发](https://man.openbsd.org/ssh#L)

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 ubuntu@ECS_IP
```

现在做两种核验。

1. 浏览器点「载入示例」，生成并下载保护 WAV 和恢复包。输错一次口令，观察失败提示，再用正确口令恢复。三条音轨可播放后，记录对比区的 SHA-256 结果。
2. 在已解压的本机项目目录运行 `py check_web.py --base-url http://127.0.0.1:8765 --carrier`，也可以在 ECS 的项目目录用 `.venv/bin/python check_web.py --carrier` 运行。脚本验证健康检查、区间内外采样、口令错误和篡改拒绝，以及两种保存方式的逐字节恢复。保存实际运行结果和截图用于验收。关闭 SSH 隧道与前台服务后，按课程安排确认实例、云硬盘及公网 IP 的保留期限。

如果验证失败，先在 ECS 上确认 `curl http://127.0.0.1:8765/api/health` 是否返回，然后检查本机 SSH 窗口是否成功建立转发。前者隔离应用启动问题，后者隔离网络路径问题。
