# 在一台华为云 ECS 上部署两个音频水印方法

[项目说明](../README.md) · [服务配置](watermark-demo.service) · [推理服务](server.py)

A054 与 A014 共用一套前端和一个 Python 推理进程。Nginx 负责 HTTPS，后端只监听 `127.0.0.1:8765`，并提供方法配置、模型推理和临时结果下载。2026 年 12 月 20 日，两种方法均通过公网浏览器测试和手机流量测试。实际演示使用公网 IPv4 证书，下文以已有证书的 `demo.example.org` 为例说明手动部署过程。

## 1. 环境与运行方式

本地复现请按 [README](../README.md#本地运行) 安装依赖。以下云端步骤适用于新建的 Ubuntu 24.04 x86_64 实例，参考配置为 4 vCPU、16 GiB 内存和 40 GiB 系统盘。两个模型均在 CPU 上运行。首次请求时加载并校验权重，因此健康检查成功只能说明服务已启动。

公网访问使用 TCP 443，SSH 管理入口只允许可信来源访问。使用 HTTP 验证签发或续期证书时，还要保留相应的 80 端口验证路径。部署前确认 `/opt/course-audio` 未被其他应用占用。

## 2. 构建和上传

在本机仓库根目录安装前端依赖后执行下列命令。将 `USER` 和 `HOST` 换为服务器上的登录用户名和地址。命令假定三个压缩包已下载到仓库的上级目录，可根据实际保存位置调整路径。

```powershell
npm.cmd run build
tar -czf ../course-source.tar.gz dist public/methods algorithms/server.py algorithms/audio_io.py algorithms/a014_audiomarknet algorithms/a054_dear algorithms/evidence algorithms/requirements.txt algorithms/checksums.json algorithms/import_models.py algorithms/watermark-demo.service
scp ../course-source.tar.gz ../A054-weights.zip ../A014-weights.zip ../AudioMarkNet_artifacts.zip USER@HOST:~/
ssh USER@HOST
```

构建完成后，`dist/samples/a054_dear/field/` 应包含两份合成播放文件及清单。部署包只需要公开样例和运行文件，请将个人录音留在采集设备上。

## 3. 安装与启动

登录云主机后，以普通用户创建虚拟环境并安装应用依赖。创建系统目录和注册服务时使用 `sudo`。

```bash
sudo apt-get update
sudo apt-get install -y python3-venv libsndfile1 libgomp1 unzip
sudo mkdir /opt/course-audio
sudo chown "$(id -un):$(id -gn)" /opt/course-audio
cd /opt/course-audio
umask 022
python3 -m venv .venv
```

解压部署包并运行导入程序。该程序从三个压缩包中读取指定文件，逐个核对 SHA-256 后再写入模型目录。

```bash
tar -xzf "$HOME/course-source.tar.gz"
.venv/bin/python algorithms/import_models.py "$HOME/A054-weights.zip" "$HOME/A014-weights.zip" "$HOME/AudioMarkNet_artifacts.zip"
```

确认终端输出六条 `OK`，分别对应三个权重和三个作者源码文件，再安装 CPU 版依赖并注册系统服务。

```bash
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
.venv/bin/python -m pip install -r algorithms/requirements.txt
chmod -R a+rX algorithms public dist
sudo install -m 644 algorithms/watermark-demo.service /etc/systemd/system/watermark-demo.service
sudo systemctl daemon-reload
sudo systemctl enable --now watermark-demo
sudo systemctl status watermark-demo --no-pager
curl --retry 12 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8765/health
```

服务应显示 `active (running)`，健康检查返回的 `methods` 应同时包含 `a054_dear` 和 `a014_audiomarknet`。若启动失败，运行 `sudo journalctl -u watermark-demo -n 60 --no-pager` 查看日志。结果文件保存在进程内存中，因此使用单个工作进程，确保同一个进程能处理后续下载请求。

## 4. 上线前验证

在本机确认 8765 端口空闲，然后运行 `ssh -N -L 8765:127.0.0.1:8765 USER@HOST`。保持该窗口打开，在另一窗口切换到仓库根目录，执行 `node scripts/verify_watermarks.mjs`。测试会使用公开音频检查两种方法的实际推理与结果下载。完成后关闭隧道窗口即可。

## 5. 配置 HTTPS

以下示例使用同一个站点提供页面和推理服务。将示例域名及证书路径替换为实际配置，确保站点保留 `/methods/`、`/process` 和 `/files/` 路径。若使用独立的课程前端，还需将该前端的完整来源通过 `--allow-origin` 传给服务，来源只包含协议、主机及可选端口。

在服务器上运行 `sudo systemctl edit watermark-demo`，在编辑器指定区域写入以下配置。`--public-base` 决定后端向浏览器返回的推理地址。

```ini
[Service]
ExecStart=
ExecStart=/opt/course-audio/.venv/bin/python -B -u algorithms/server.py --only both --public-base https://demo.example.org
```

保存后依次执行 `sudo systemctl daemon-reload` 和 `sudo systemctl restart watermark-demo`。由 Python 服务提供的配置会自动使用新的 HTTPS 地址。如果另行托管静态页面，需要同步修改该站点两份方法 JSON 中的 `adapter.endpoint`，再重新构建。

在已安装 Nginx 并备好证书的服务器上，新建 `/etc/nginx/conf.d/course-audio.conf`。示例将上传大小限制为 13 MiB，以容纳 12 MiB 音频及表单开销。请求限速仅作用于推理接口。

```nginx
limit_req_zone $binary_remote_addr zone=audiojobs:10m rate=12r/m;
server {
    listen 443 ssl;
    server_name demo.example.org;
    ssl_certificate /实际路径/fullchain.pem;
    ssl_certificate_key /实际路径/privkey.pem;
    client_max_body_size 13m;
    proxy_read_timeout 180s;
    access_log off;
    location = /process {
        limit_req zone=audiojobs burst=12 nodelay;
        limit_req_status 429;
        proxy_pass http://127.0.0.1:8765;
    }
    location / {
        proxy_pass http://127.0.0.1:8765;
    }
}
```

## 6. 公网验收与维护

在服务器执行 `sudo nginx -t && sudo systemctl reload nginx`。随后从本机执行 `node scripts/verify_watermarks.mjs https://demo.example.org`，确认两种方法均通过测试。还可以用手机移动网络打开站点，分别运行 A054 的合成旋律和 A014 的双模型对照，检查播放、图片预览和 JSON 下载。浏览器中的推理请求应指向公网 HTTPS 站点。

证书更新后需重新加载 Nginx。若页面能打开但处理失败，先确认方法配置中的请求地址，再检查服务日志。HTTP 503 可能表示上一次推理仍在执行或模型文件缺失，HTTP 429 表示请求过于频繁。请根据返回的错误信息处理。

演示结束后可运行 `sudo systemctl stop watermark-demo` 停止服务。停止进程会清空临时结果，云资源的释放和费用需另行在控制台核对。
