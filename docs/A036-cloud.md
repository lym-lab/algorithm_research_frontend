# Voice Guard 云端部署

[回到提交说明](../README.md) · [启动脚本](../algorithms/group_a036_voice_guard/cloud.sh) · [后端版本](https://github.com/Abyss-sword/Voice-Guard/tree/ae7dd0450ff9f48f6d827abbc16627e2ec2be198) · [原实验环境记录](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/docs/evidence/2026-11-09-discriminant/runtime-environment.json)

下面以本地运行网页、服务器运行模型为例。通过 SSH 转发端口就能在浏览器中访问模型，无需申请域名或公开推理端口。前后端都部署在云端的情况见第 6 节。

## 1. 选机器和运行环境

| 项目 | 华为云实测环境 | 其他配置 |
| --- | --- | --- |
| 系统 | Ubuntu 22.04 x86-64，Python 3.10.12 | 推荐同版，可用 Python 3.10–3.12。Linux 命令用 Bash。 |
| 计算 | 1 张 Tesla T4，约 15 GiB 可用显存 | 有兼容的 NVIDIA 卡就选 `cuda`，无卡选 `cpu`。型号不参与代码判断。 |
| 框架 | torch、torchaudio 均为 2.5.1+cu124 | 对齐实验优先 `cu124`。同版本另支持 `cu121`、`cu118`、`cpu`。切换构建时换虚拟环境。 |
| 容量 | 单任务串行运行 | 建议预留 4 核、16 GB 内存、20 GB 空闲磁盘，实际占用取决于任务。 |
| 浏览器端 | Node.js 26，npm 11，Edge | 使用 Node.js 22 或 26，装在运行前端的机器上。只测 API 无需 Node。 |

GPU 主机优先选带驱动的镜像，用 `nvidia-smi` 确认系统能识别显卡。根据驱动选择 [PyTorch 2.5.1 的安装版本](https://pytorch.org/get-started/previous-versions/#v251)。启动脚本会尝试在显卡上运行一次张量运算。

使用 SSH 隧道时，安全组只需允许本机访问 SSH 端口。服务器需要能访问 GitHub、PyPI 和 PyTorch 下载站。

## 2. 在本地准备代码和权重

以下例子用 SSH 别名 `vg-lab`。在本机 `~/.ssh/config`（Windows 为 `%USERPROFILE%\.ssh\config`）追加一段，按云平台连接信息替换主机名、用户名、端口和私钥路径。用密码登录时删除 `IdentityFile` 行。已有可用别名可直接沿用。私钥只保存在本地电脑。

```sshconfig
Host vg-lab
    HostName gpu.example.edu
    User ubuntu
    Port 22
    IdentityFile ~/.ssh/lab-key
```

```sh
ssh vg-lab "uname -m && python3 -V && df -h ."
```

在本地克隆仓库。已有该分支时，进入项目目录运行 `git pull --ff-only`。

```sh
git clone --depth 1 --branch group_a036_submission https://github.com/Abyss-sword/algorithm_research_frontend.git
cd algorithm_research_frontend
git rev-parse HEAD
```

从[百度网盘](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs)下载 `VoiceGuard-A036.zip`，提取码 `9ibs`。放在当前目录，保持 ZIP 格式。下面的 `vg-a036.zip` 是上传到服务器家目录的副本名，可改，改后同步修改第 3 节的 `A036_BUNDLE`。

```sh
scp VoiceGuard-A036.zip vg-lab:vg-a036.zip
ssh vg-lab
```

## 3. 在云服务器安装和启动

以下命令在 **SSH 登录后的终端**运行。Ubuntu 示例使用系统 Python。已有云平台管理的 Python 3.10–3.12、Git、curl、venv 和 libsndfile 时可跳过系统安装。没有 sudo 时请选择带上述工具的镜像，或请管理员安装。

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates python3 python3-venv python3-pip libsndfile1
```

选择一个有写权限的新目录，下面示例用 `$HOME/a036-course`。如使用持久化数据盘，只改第一行。两端 `git rev-parse HEAD` 应一致，避免一端还在旧分支。

```bash
export A036_ROOT="$HOME/a036-course"
git clone --depth 1 --branch group_a036_submission https://github.com/Abyss-sword/algorithm_research_frontend.git "$A036_ROOT"
cd "$A036_ROOT"
git rev-parse HEAD
python3 -V
uname -m
```

将配置保存在仓库根目录的 `.env.a036-server`，文件由 Git 忽略。下面以 Tesla T4 为例。CPU 主机请先将 `A036_DEVICE` 和 `A036_TORCH` **都改为 `cpu`**，`A036_VENV` 改为 `.local-a036/venv-cpu`。如有多张卡，可在文件中再写 `export CUDA_VISIBLE_DEVICES=1` 选择第二张卡。不要把登录凭据放入此文件。

```bash
cat > .env.a036-server <<'CONFIG'
export A036_DEVICE=cuda
export A036_TORCH=cu124
export A036_PYTHON=python3
export A036_VENV=.local-a036/venv-cu124
export A036_THREADS=2
export A036_PORT=8020
export A036_BUNDLE="$HOME/vg-a036.zip"
CONFIG
source .env.a036-server
if [ "$A036_DEVICE" = cuda ]; then nvidia-smi; fi
bash algorithms/group_a036_voice_guard/cloud.sh setup
```

`A036_THREADS` 为数值运算线程数，默认 2，可按机器的 CPU 配额设置。`setup` 创建独立虚拟环境并安装[推理依赖](../algorithms/group_a036_voice_guard/requirements.txt)。GPU 环境应显示正确的 torch 和 torchaudio 构建及 `GPU visible True`。安装成功后启动服务，保持终端运行。

```bash
bash algorithms/group_a036_voice_guard/cloud.sh run
```

首次启动会验证约 120 MB 的网盘包，获取固定提交 `ae7dd0450ff9f48f6d827abbc16627e2ec2be198`，将模型、两个注册库和参考录音恢复至 `.local-a036/Voice-Guard/`。GPU 模式还会打印显卡型号和运行时。看到 `Uvicorn running on http://127.0.0.1:端口` 后进入下一步。服务只监听服务器本机。

重新登录后，先 `cd` 到刚才的项目目录，执行 `source .env.a036-server` 和 `bash algorithms/group_a036_voice_guard/cloud.sh run` 即可。切换框架构建时，换一个 `A036_VENV` 再执行 `setup`。`A036_SOURCE` 可选，用来指向已检出上述提交的完整算法 Git 仓库。相对路径均从前端仓库根目录解析。

## 4. 转发端口并启动网页

在本地另开终端，运行下面的命令并保留该窗口。`18020` 是本地端口，`8020` 对应服务器上的 `A036_PORT`。SSH 登录端口由第 2 节的别名决定。

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18020:127.0.0.1:8020 vg-lab
```

隧道成功后通常没有新提示。在本地浏览器打开 [健康检查](http://127.0.0.1:18020/health)，应看到 `status` 为 `ok`，`methods` 包含 `vg-adaptive`。如果使用云工作台自带的端口转发功能，可将它提供的本机地址替换下面的 `127.0.0.1:18020`。

在本地第三个终端进入第 2 节的前端目录。Windows PowerShell 用以下命令。

```powershell
npm.cmd ci --no-audit --no-fund
$env:VITE_A036_ENDPOINT = 'http://127.0.0.1:18020/process'
npm.cmd run dev -- --port 5173 --strictPort
```

Linux 或 macOS 终端改用以下命令。

```bash
npm ci --no-audit --no-fund
VITE_A036_ENDPOINT=http://127.0.0.1:18020/process npm run dev -- --port 5173 --strictPort
```

打开 [A036 工作台](http://127.0.0.1:5173/#/methods/group_a036_voice_guard)。**确认页面显示“推理接口 · 127.0.0.1:18020”**。上传、进度和结果下载都走这条隧道。浏览器显示的是隧道入口，推理发生在云机器上。

| 哪个端口被占用 | 改哪里 |
| --- | --- |
| 云端 `8020` | 改服务器 `A036_PORT`，重启后端，并改 `-L` 最右边的端口。 |
| 电脑 `18020` | 改 `-L` 左侧端口和 `VITE_A036_ENDPOINT`，同步修改健康检查地址。 |
| 网页 `5173` | 只改 `npm run dev` 的 `--port` 和浏览器地址。 |

`VITE_A036_ENDPOINT` 必须是以 `/process` 结尾的完整 HTTP(S) 地址或站内路径，例如 `/api/process`。如需长期使用，写入前端根目录的 `.env.local`，每次改动后重启 Vite 或重新构建。切回本机默认值时删除该变量并新开终端。**不要把 SSH 密钥、口令等写进前端变量。**

## 5. 测试推理和复核实验结果

### 网页测试

选「谱投影 · p225」→「用样例试一试」→「开始处理」。确认是 `vg-fast`，开启快速模式和保留完整音频，第二条录音留空。服务器终端会打印优化进度。网页结果应有 5 段音频和 1 份 JSON。再选「模仿结果 · p234」并重新加载样例，确认两个输入框已自动填入原音和参考句，即可运行 `vg-adaptive`。输出中 `protection.selected` 是最终保留的方案，`decisions` 记录各候选是否被采用。

### 命令行测试

也可以直接测试接口。在另一个 SSH 终端进入服务器的前端仓库目录。若第 3 节更换了路径，在这里也要相应修改。运行一次真实请求需要等待，避免同时重复提交。

```bash
cd "$HOME/a036-course"
source .env.a036-server
bash algorithms/group_a036_voice_guard/cloud.sh check
```

看到 `Real HTTP request and all six downloads passed` 表示通过。检查脚本用 p225 的短录音跑快速谱投影，**留空注册编号**，同时检查服务健康状态并下载六个文件到 `outputs/cloud-check/`。它与网页 p225 预填编号的测试条件略有不同。原始任务目录是 `.local-a036/Voice-Guard/outputs/platform_jobs/<任务编号>/`，若指定 `A036_SOURCE` 则位于对应源码目录下。结果含原声，测试结束可自行清理。取消网页等待不会中断已经开始的服务器计算。

### 复核实验统计

在服务器的前端仓库根目录，执行以下命令核对 46 组有效对照的统计。只重新读取已经保存的逐组分数。

```bash
source .env.a036-server
PYTHON_ABS=$(realpath -s "$A036_VENV/bin/python")
cd "${A036_SOURCE:-.local-a036/Voice-Guard}"
"$PYTHON_ABS" tools/paired_full_report.py --read docs/evidence/2026-12-13-blind/vg-full.json
```

`original` 保留原四组结果（4、30、35、38 组成功），`full` 是关闭快速模式的 VG（6/46）。五组共用 46 组有效对照。网页对单次上传计算 ECAPA 相似度，不能直接得出 82.6%。要从原始语料重跑整批实验，还需 VCTK 音频与转写、目标嵌入库、GE2E、MOSNet 和 Whisper small.en 等资源。120 MB 包用于推理，未包含整批评测资源。详见[实验设计及重跑条件](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/docs/40_VG完整步数对照.md)。

## 6. 可选部署方式

### 前后端都在服务器，浏览器仍在本地电脑

云端安装 Node.js 后，在云端项目目录运行 `npm ci` 和 `npm run dev -- --port 5173 --strictPort`，不设置 `VITE_A036_ENDPOINT`。在本地同时转发两个端口。以下假定服务器 API 端口为 8020，网页端口为 5173。

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:5173:127.0.0.1:5173 -L 127.0.0.1:8020:127.0.0.1:8020 vg-lab
```

浏览器仍使用 `http://127.0.0.1:5173/#/methods/group_a036_voice_guard`。如果本机 8020 已占用，可像第 4 节那样将转发左端改为 18020，并在**运行 Vite 的机器**设置 `VITE_A036_ENDPOINT=http://127.0.0.1:18020/process`。

### 前端和推理分别在两台服务器

在 SSH 配置里增加前端主机别名 `vg-web`，推理主机仍为 `vg-lab`。在 `vg-web` 上克隆前端仓库，运行 `npm ci` 和 `npm run dev -- --port 5173 --strictPort`，保持默认配置。推理主机执行第 3 节。在本地开两个终端，分别执行下面的命令。每条命令都将一个本地端口转发到对应的服务器。

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:5173:127.0.0.1:5173 vg-web
```

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8020:127.0.0.1:8020 vg-lab
```

浏览器打开 `http://127.0.0.1:5173/#/methods/group_a036_voice_guard`。浏览器直接请求第二条隧道的 8020 端口，因此两台服务器无需互相开放端口。

### 需要长期运行后端时

对支持 systemd 的 Ubuntu 服务器，可用以下方式替代第 3 节的前台 `run`。先按 `Ctrl+C` 结束前台进程，保留环境文件。以下命令从服务器的前端仓库根目录执行，自动使用当前用户、当前目录和所选端口。示例假设仓库绝对路径不含空格。云平台的临时容器若没有 systemd，继续用前台方式即可。

```bash
APP_DIR=$(pwd -P)
APP_USER=$(id -un)
sudo tee /etc/systemd/system/a036-voiceguard.service >/dev/null <<UNIT
[Unit]
Description=A036 Voice Guard inference
After=network-online.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
ExecStart=/bin/bash -c 'source .env.a036-server && exec bash algorithms/group_a036_voice_guard/cloud.sh run'
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now a036-voiceguard
sudo systemctl status a036-voiceguard --no-pager
```

修改配置后执行 `sudo systemctl restart a036-voiceguard`。查看日志用 `sudo journalctl -u a036-voiceguard -n 60 --no-pager`，停用用 `sudo systemctl disable --now a036-voiceguard`。

### 通过自己的 HTTPS 域名公开演示

仅在需要共享网址时使用。把自己的域名解析到服务器，开放 TCP 80/443，API 仍监听 `127.0.0.1`。先按 [Caddy 官方安装说明](https://caddyserver.com/docs/install#debian-ubuntu-raspbian) 安装 Caddy。以下假定前端和推理服务在同一台服务器。先替换 `SITE_HOST`，再从服务器前端仓库根目录构建。`SITE_DIR` 指向专用静态目录，权重和私钥均不放入其中。

```bash
source .env.a036-server
SITE_HOST=voice.example.edu
SITE_DIR=/var/www/a036-site
npm ci --no-audit --no-fund
VITE_A036_ENDPOINT=/api/process npm run build
sudo install -d -m 755 "$SITE_DIR"
sudo cp -R dist/. "$SITE_DIR/"
cat > outputs-a036.Caddyfile <<CADDY
$SITE_HOST {
    handle_path /api/* {
        reverse_proxy 127.0.0.1:$A036_PORT {
            transport http {
                response_header_timeout 3600s
                read_timeout 3600s
            }
        }
    }
    handle {
        root * $SITE_DIR
        file_server
    }
}
CADDY
```

将生成的 `outputs-a036.Caddyfile` 站点块加入 `/etc/caddy/Caddyfile`，保留已有站点。确认同一域名只定义一次，再执行以下命令。`handle_path` 会去掉 `/api` 前缀，所以后端收到 `/process`、`/progress/...` 和 `/files/...`。仅发布 `dist/` 内容，不要把项目根目录用作网站目录。

```bash
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
curl -fsS "https://$SITE_HOST/api/health"
echo "https://$SITE_HOST/#/methods/group_a036_voice_guard"
```

实际访问输出的网址，按第 5 节验证。若有独立 HTTPS 接口，构建时可设 `VITE_A036_ENDPOINT=https://你的接口域名/api/process`。地址会写入前端构建产物，不要填入任何密钥。公开站点会接受外部任务，仅供自己使用时，优先选 SSH 转发。

## 7. 如何定位配置问题

| 现象 | 优先检查 |
| --- | --- |
| `CUDA unavailable` 或 CUDA 运算失败 | 在实际运行服务的终端运行 `nvidia-smi`。检查实例是否挂载 GPU、驱动是否兼容轮子、`CUDA_VISIBLE_DEVICES` 是否选对卡。无可用卡时改用 CPU 环境。 |
| `No matching distribution` | 检查 `uname -m`、`python3 -V` 和 `A036_TORCH`。本方案按 Linux x86-64 编写。换构建前新建虚拟环境。 |
| 安装慢或连接中断 | 可通过 `PIP_INDEX_URL` 指定可用的 PyPI 镜像。脚本会从 PyTorch 官方源下载对应版本的 torch 和 torchaudio。 |
| 找不到 ZIP 或源码 | `ls -lh "$A036_BUNDLE"`，确认上传的用户与启动用户一致。源码拉取需要访问 GitHub。可从已有 Git 检出复制完整目录（含 `.git`），用 `A036_SOURCE` 指定。 |
| 云端健康检查通，电脑不通 | 确认隧道终端没有退出，检查服务器实际端口与 `-L` 右端是否相同。若平台禁止 SSH 转发，使用其端口映射服务或 HTTPS 方案。 |
| 页面仍显示旧地址 | 确认打开的是自己启动的页面。查看当前终端和 `.env.local` 里的 `VITE_A036_ENDPOINT`，重新启动 Vite 或重新构建。 |
| 能打开页面，上传或下载失败 | 先在服务器执行 `cloud.sh check`，再检查代理是否覆盖整个 `/api/`、超时是否足够、浏览器能否读结果 URL。 |

[Ubuntu CPU 测试记录](../algorithms/group_a036_voice_guard/ubuntu-check.json)使用 Ubuntu 22.04 / WSL、Python 3.10.12、torch 2.5.1+cpu 和非默认端口。`setup` 安装依赖后，`run` 和 `check` 在端口 18592 完成一次真实推理与 6 个文件下载（63.11 秒）。另一次用 Edge 从 5189 访问 18367，经 WSL 本机转发验证。排队时的“等待 GPU”是通用队列提示，实际设备以启动命令和日志为准。T4 的运行环境见页首。
