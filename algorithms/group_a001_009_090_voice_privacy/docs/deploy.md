# 部署手册（华为云 ECS + Docker）

> 目标：**公网 URL + `/health` 200 + 助教能自己点完"上传→保护→试听→攻击→复评"**，
> 也就是课程"华为云部署 10 分"的三条判据。
> **状态：已在一台华为云 ECS（Ubuntu 22.04 / 8 vCPU / 16 GB / 无 GPU）上完成实测**（2026-12-10），
> 公网地址 `http://<HUAWEI_ECS_PUBLIC_IP>:8000`，两个模型都 `ready:true`。见 §11 实测记录。

---

## 实测环境（本次真实部署）

| 项 | 值 |
| --- | --- |
| 规格 | 通用计算型，8 vCPU / 16 GB 内存 / 59 GB 系统盘（**无 GPU**） |
| 镜像 | Ubuntu 22.04.5 LTS |
| 公网 | EIP 按流量计费，带宽上限 100 Mbit/s |
| 运行方式 | **原生 Python 3.10 + systemd**（`e2e.service`），非 Docker |
| 公网地址 | `http://<HUAWEI_ECS_PUBLIC_IP>:8000` |

为什么最后没用 Docker：这台机器到 PyPI 的链路对个别包（pillow）反复超时，Docker 构建卡在 pip 阶段；
**同样的依赖在原生的 systemd 服务里跑通了**。两个方案都保留（见 §5 与 §5.1），GPU 机型建议用 Docker。

---

## 0. 先选形态（这一步决定花多少钱）

| 形态 | 规格 | 能演示什么 | 成本（参考） | 建议 |
| --- | --- | --- | --- | --- |
| **A. ECS + GPU（推荐）** | 推理加速型 `pi2.2xlarge.4`（8 vCPU / 32 GB / 1×T4 16 GB） | a001 500 步（约 2–3 min/条）+ a009 实时 | 约 **7–11 元/小时** | 验收当天开 4–6 小时 ≈ **50 元** |
| B. ECS + CPU | 通用型 `s6.2xlarge.2`（8 vCPU / 16 GB） | a009 完全够（RTC≈3e-3）；a001 只能跑 20–50 步（1–3 min/条） | 约 **1.5–2 元/小时** | 省钱的验收周常驻方案 |
| C. 本地机器 + 内网穿透 | 你现在的 4070 笔记本 | 全都能跑 | 0 元 | **兜底**：云主机故障时用（ngrok/frp，但 URL 不是华为云） |

> 云端部署成本控制建议：**EIP 选按流量计费**、GPU 用完立刻关机、控制台设 300/500 元预警。

---

## 1. 控制台买机器（约 10 分钟）

**弹性云服务器 ECS → 购买**

| 项 | 选什么 | 为什么 |
| --- | --- | --- |
| 计费模式 | 按需计费 | 用完就关 |
| 区域 | 离你近的（如华北-北京四） | 延迟低 |
| 规格 | `pi2.2xlarge.4`（GPU）或 `s6.2xlarge.2`（CPU） | 见 §0 |
| 镜像 | **Ubuntu 22.04 server 64bit**（公共镜像） | 脚本按 Ubuntu 写 |
| 系统盘 | 60 GB 高 IO | 镜像 9 GB + 权重 3 GB + 余量 |
| 网络 | 默认 VPC，**自动分配 EIP，按流量计费** | 按带宽计费关机也扣钱 |
| 安全组 | 入方向放通 **22**（SSH）、**8000**（服务） | 少 8000 外面访问不到 |
| 登录 | 密钥对 或 密码 | `scp` 上传权重要用 |

> GPU 机型若选"公共镜像 Ubuntu"，**可能没有 NVIDIA 驱动**，见 §2.2。

---

## 2. 上机准备

### 2.1 登录

```bash
ssh root@<EIP>
```

### 2.2 GPU 机型：确认 / 安装驱动

```bash
nvidia-smi        # 有输出就跳过本步
```

没有的话：

```bash
apt-get update && apt-get install -y ubuntu-drivers-common
ubuntu-drivers devices          # 看推荐版本
ubuntu-drivers autoinstall
reboot                          # 必须重启
nvidia-smi                      # 重启后再确认
```

### 2.3 系统依赖

```bash
apt-get update && apt-get install -y git python3 python3-yaml curl ca-certificates
```

---

## 3. 装 Docker（+ GPU 直通）

```bash
git clone -b group_a001_009_090_submission https://github.com/nothing-4413/algorithm_research_frontend.git /opt/algorithm_research_frontend
cd /opt/algorithm_research_frontend/algorithms/group_a001_009_090_voice_privacy
cd /opt/e2e
sudo bash deploy/install_docker.sh
```

脚本做三件事：装 `docker-ce + compose-plugin`（优先华为云镜像源）→ 有 GPU 时装
`nvidia-container-toolkit` 并 `nvidia-ctk runtime configure` → 用 `hello-world` 与
`--gpus all nvidia-smi` 自检。期望看到：

```
docker 26.x
docker OK
GPU 直通 OK
```

---

## 4. 拿权重（最容易卡的一步）

### 4.1 HF 上的 6 份（约 2.9 GB）

```bash
cd /opt/e2e
export HF_ENDPOINT=https://hf-mirror.com      # 国内直连镜像，不需要代理
python3 tools/download_weights.py
```

> 下载器支持 `HF_ENDPOINT`；境外机器删掉这行即走 huggingface.co。
> 下完会自动写 `weights/manifest.json`（含 sha256）。

### 4.2 VITS `pretrained_ljs.pth` 只能本地上传（139 MB）

它只在 Google Drive。**在你自己的电脑上**执行：

```powershell
# Windows PowerShell
ssh root@<EIP> "mkdir -p /opt/e2e/checkpoints/VITS"
scp "C:\Users\20106\Desktop\语音识别\e2e-vguard\checkpoints\VITS\pretrained_ljs.pth" root@<EIP>:/opt/e2e/checkpoints/VITS/
```

```bash
# macOS / Linux
scp ./checkpoints/VITS/pretrained_ljs.pth root@<EIP>:/opt/e2e/checkpoints/VITS/
```

### 4.3 校验

```bash
cd /opt/e2e && python3 tools/check_weights.py     # 期望最后一行 ALL OK
```

---

## 5. 一键构建 + 启动 + 自检

```bash
cd /opt/e2e
bash deploy/setup_app.sh              # GPU 机型
# CPU_ONLY=1 bash deploy/setup_app.sh # 只有 CPU
```

脚本顺序：拉代码 → `tasks.py upstream`（三个上游仓库，pin commit）→ 拉权重 → 建
`checkpoints` 软链接 → 构建镜像 → `docker compose up -d` → 轮询 `/health`（最多 6 分钟）。

> 首次构建拉 CUDA 基础镜像（约 5 GB）+ torch（2.4 GB），**10–15 分钟**；
> 之后改代码只需 `docker compose -f docker/docker-compose.yml up -d --build`（1–2 分钟）。

成功标志：

```
{"status":"ok","device":"cuda","models":[{"slug":"a001",...,"ready":true},{"slug":"a009",...,"ready":true}]}
服务已就绪： http://<EIP>:8000/
```

### 5.1 部署后自检（每次改动都跑）

```bash
bash deploy/smoke.sh http://<EIP>:8000
```

依次检查：`/health` → `/api/models` → a009 保护一次 → a001 保护一次（20 步）→ 下载受保护音频 → 首页。
最后打印 `SMOKE OK`。

### 5.2 外网 / 手机验证

浏览器打开 `http://<EIP>:8000/`，下拉框切 a001 / a009，传一条 wav，点"开始保护"。

---

## 6. 验收当天的用法

1. **提前一天**开机器跑一遍 `smoke.sh`，确认 `/health` 200；
2. 验收前 30 分钟再跑一次（欠费/重启是最常见事故）；
3. 演示顺序：`a009` 实时（几秒）→ 讲实时性；`a001` 500 步（GPU 2–3 min）→ 讲强保护 + 发音破坏；
   最后走"攻击/信道模拟"→ 讲二次压缩后保护是否存活；
4. 准备**预录 60 秒视频**，断网时放。

---

## 7. 常见故障（按出现频率）

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 浏览器打不开 `:8000` | 安全组没放通 | 控制台 → 安全组 → 入方向加 `TCP:8000 0.0.0.0/0` |
| `docker: command not found` | §3 没跑或失败 | 重跑 `bash deploy/install_docker.sh`，看 apt 源报错 |
| `could not select device driver "" with capabilities: [[gpu]]` | `nvidia-container-toolkit` 没配 | `nvidia-ctk runtime configure --runtime=docker && systemctl restart docker` |
| 宿主机 `nvidia-smi` OK、容器里没有 | 同上 / 驱动太老 | 同上；驱动 < 525 建议升级 |
| `/health` 一直 `degraded` | 权重缺 / 路径不对 | `docker compose logs --tail=100`，多半是 `checkpoints/VITS/pretrained_ljs.pth` 没上传 |
| 下载权重卡住 | 没设 HF 镜像 | `export HF_ENDPOINT=https://hf-mirror.com` 再跑 |
| 保护时 CUDA OOM | 长音频 / 轮数太高 | 前端把轮数降到 100；或 `E2E_CHUNK_SECONDS=8` |
| a001 要 2–3 分钟，以为卡死 | 500 步就是慢 | 正常；演示先用 20–50 步预热 |
| 构建 `failed to solve` / 空间不足 | 系统盘 < 40 GB | 扩盘或 `docker system prune -af` |
| 改了代码容器没变 | 没 rebuild | `docker compose -f docker/docker-compose.yml up -d --build` |

---

## 8. 成本控制

| 项 | 建议 |
| --- | --- |
| EIP | **按流量计费**（按带宽计费关机也扣） |
| GPU | 不演示就**关机**（不是只停容器） |
| 镜像 | 构建完 `docker system prune -af` 清中间层，省 3–5 GB |
| 预警 | 控制台设 300 / 500 元两档 |
| 常驻 | 验收周用 CPU 机型（约 1.5 元/小时），GPU 只在排练与当天开 |

---

## 9. 本仓库提供了什么 / 没提供什么

**已提供（可执行）**
- `deploy/install_docker.sh`：Docker + NVIDIA 容器运行时
- `deploy/setup_app.sh`：拉代码/上游/权重 + 构建 + 启动 + 健康轮询
- `deploy/smoke.sh`：部署后自检（对应验收三条判据）
- `docker/Dockerfile`、`docker/docker-compose.yml`、`docker/docker-compose.cpu.yml`、`.dockerignore`
- `tools/download_weights.py`：支持 `HF_ENDPOINT`（hf-mirror）与 `E2E_PROXY`

**没提供（需要你）**
- 华为云账号、ECS 实例、EIP、安全组
- VITS 权重上传（只有 Google Drive 一条路）
- 网盘里的权重直链（课程要求写进 README）
- 云端实测截图 / 录屏（部署完补一张 `curl /health` 截图进 `docs/`）

---

## 10. 没有 GPU 也能验收的最小路径

```bash
CPU_ONLY=1 bash deploy/setup_app.sh
```

- **a009**：CPU 上 RTC≈0.003，5 秒音频 **15 ms** 出结果 → 实时演示没问题；
- **a001**：前端把"迭代轮数"改成 **20**，5.8 s 音频约 **60–90 秒**（实测 20 步 SNR 已到 19.04 dB，
  与 500 步的 19.19 dB 几乎一样）→ 演示够用，不会当场卡住；
- 加分项的矩阵图、频带图提前在本地跑好，云端只做演示。

---

## 11. 实测记录（2026-12-10，华为云 ECS，无 GPU）

**地址**：`http://<HUAWEI_ECS_PUBLIC_IP>:8000`

```
GET /health
{"status":"ok","device":"cpu",
 "models":[{"slug":"a001","fingerprint":"b53a33c79e2bcf01","ready":true},
           {"slug":"a009","fingerprint":"833df8ad921faddb","ready":true}],
 "git_sha":"2fdb902","error":null}
```

| 测试 | 结果 |
| --- | --- |
| a009 保护 5.8 s 音频 | **2.6 s 端到端**，protect 60 ms，**RTC 6.2e-4**，SNR 10.80 dB，STOI 0.844 |
| a001 保护 5 步 | 12.3 s 端到端（protect 11.65 s），SNR 16.68 dB，STOI 0.911 |
| 受保护音频下载 | 200，185 KB |
| 前端首页 | 200 |
| 服务常驻 | `systemctl enable --now e2e`（重启自动拉起） |
| 首次 UFP 训练 | 20 条 × 40 步，CPU 上约 **10 分钟**（`python3 tools/fit_a009.py`，产物 460 KB `.npz`） |

**CPU 上的性能结论**：

- **a009 完全够用**（RTC≈6e-4，实时演示无压力）；
- **a001 每步约 2.3 s**：20 步 ≈ 45 s、50 步 ≈ 2 分钟、500 步 ≈ 20 分钟 → 演示用 **20–50 步**，
  SNR 已经到 16–19 dB，与 500 步差别很小；
- 8 vCPU/16 GB 是这条链路的下限，2 GB 内存会在加载模型时就 OOM。

### 11.1 本次部署踩到的坑（都已修进脚本）

| 现象 | 原因 | 修复 |
| --- | --- | --- |
| `tasks.py upstream` 报 `Unsupported SSL backend 'openssl'` | 为 Windows 写的 `-c http.sslBackend=openssl` 在 Linux 上无效 | 按平台给 git 参数（`_git_flags()`） |
| github.com clone 超时 | 云主机到 GitHub 不稳定 | 本地打包 `third_party` 用 `scp` 上传（脚本支持，见 §12） |
| `docker build` 卡在 pip | 容器到 PyPI 的读超时（个别包 15 s 断流） | `PIP_DEFAULT_TIMEOUT=120` + 重试 + 清华镜像 |
| `Router.__init__() got an unexpected keyword 'on_startup'` | starlette 版本太新 | 钉 `starlette==0.37.2` |
| `pydantic_core` 符号缺失 | pydantic 与 core 版本不匹配 | 钉 `pydantic==2.8.2` + `pydantic-core==2.20.1` |
| `import torch` 报 `_C` / `typing_extensions` 缺失 | 用 `--no-deps` 装漏了传递依赖 | `deploy/native_fix_deps.sh` 多轮补齐 |
| a009 首次请求超时 | 首次要现训 UFP（CPU 约 10 分钟） | 预训练：`python3 tools/fit_a009.py` |

---

## 12. 原生部署（Docker 装不上时的兜底，本次实际用的就是它）

```bash
# 1) 系统依赖 + Python 依赖（逐包安装，绕开 pip 解析器超时）
sudo bash deploy/native_install.sh          # 或 deploy/native_install_nodeps.sh（更稳）
sudo bash deploy/native_fix_deps.sh         # 补齐传递依赖（跑 2–3 次直到无 MISS）

# 2) 预训练 a009 的通用扰动（可选，但强烈建议：省掉首次请求的 10 分钟）
E2E_DEVICE=cpu python3 tools/fit_a009.py --train 20 --steps 40

# 3) 装成 systemd 服务（重启自动拉起）
sudo cp deploy/e2e.service /etc/systemd/system/e2e.service
sudo systemctl daemon-reload && sudo systemctl enable --now e2e
curl -s http://127.0.0.1:8000/health
```

> `deploy/e2e.service` 里的环境变量（`E2E_DEVICE=cpu`、`E2E_CHUNK_SECONDS=8`、
> `HF_ENDPOINT=https://hf-mirror.com`、`HF_HOME=/opt/e2e/checkpoints/hf`）就是本次跑通的配置。

