# 华为云 ECS 的 CPU 部署

适用环境为 **Ubuntu 24.04 x86_64、Python 3.12、systemd**。华为云上有同规格的学校实例时可以复用。新建实例之前，在费用中心确认代金券支持的区域、ECS、计费方式和有效期。此包采用 SSH 隧道做课程演示，服务端固定绑定 `127.0.0.1:8765`。安全组只需要从自己的公网地址放行 SSH 22，接入机器如果由学校管理则沿用学校的 SSH 和网络策略。若老师需要自行从公网打开链接，需要另行准备满足课程要求的 HTTPS 和访问控制。

[华为云 ECS 安全组配置](https://support.huaweicloud.com/usermanual-ecs/zh-cn_topic_0030878383.html) · [ECS 密钥登录](https://support.huaweicloud.com/intl/zh-cn/usermanual-ecs/zh-cn_topic_0017955380.html)

## 先启动基础网页

在 Windows PowerShell 把基础包上传到准备好的 ECS。把示例中的密钥路径、登录用户名和公网 IP 换为学校账号下实际使用的信息。

```powershell
$Key = "C:\path\to\ecs.pem"
$Target = "root@ECS_IP"
scp -i $Key .\IO-RAE-Huawei-CPU.zip "${Target}:~/"
ssh -i $Key $Target
```

在 ECS 检查系统信息。如果已经是 root，下面的 `sudo` 可以省略。安装器自带 pip；Ubuntu 镜像已有 Python 3.12、`venv` 模块和 `ss` 时，可以直接解压运行。若系统裁剪过这些组件，再通过系统软件源补对应的 `python3-venv` 或 `iproute2`。

```bash
uname -m
python3.12 --version
python3.12 -m zipfile -e ~/IO-RAE-Huawei-CPU.zip ~/io-rae-cpu
cd ~/io-rae-cpu
sudo bash deploy/install_cpu.sh
```

安装器先校验应用文件及依赖的 SHA-256，再使用包内的 Linux wheels 创建隔离的 Python 环境。**此步骤的 Python 依赖安装不访问 PyPI**。程序由 systemd 以专用用户 `iorae-svc` 运行。使用固定文件名和端口，安装前若发现已有的服务定义不同会提示核对。安装通过后脚本会输出 HTTP 检查与恢复验证结果，并启用开机启动。更新过程中自检失败时，安装器尝试恢复上一版并打印服务日志。

## 可选的英文短语定位

基础模式已包含上传、试听、保护、分文件和单文件两条恢复路径。需要自动定位时，把 `IO-RAE-CPU-ASR-Addon.zip` 也上传到同一台 ECS，然后解压到同一个项目目录。

```bash
python3.12 -m zipfile -e ~/IO-RAE-CPU-ASR-Addon.zip ~/io-rae-cpu
cd ~/io-rae-cpu
sudo bash deploy/install_cpu.sh --with-locator
```

附加包包含已经固定的 Whisper tiny.en 模型和 Linux CPU 依赖。安装器校验模型文件，运行时以 CPU INT8 加载本地权重。网页会显示英文短语定位，随后仍可手工校对时间区间。需要切回基础模式时，再运行一次不加参数的安装命令。

部署自检确认模型已加载，并验证两种恢复方式。定位推理单独验收，以便记录具体 ECS 上的响应时间：`/opt/io-rae/current/.venv/bin/python /opt/io-rae/current/deploy/check_deploy.py --expect asr --check-locator`。两次请求分别验证定位成功和未找到目标。

## 浏览器和服务器两边验收

在本机另开 PowerShell。继续使用原来的密钥路径和登录用户；保持这第二个 SSH 窗口打开。`18765` 是电脑端口，`8765` 是 ECS 的端口。

```powershell
ssh -i "C:\path\to\ecs.pem" -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:8765 root@ECS_IP
```

打开 `http://127.0.0.1:18765`。载入内置样本，生成载体，用错误口令检查拒绝，再用正确口令恢复。记录原音与恢复 WAV 的 SHA-256 对比。若需端到端复查，也可在解压后的本机项目目录用已准备好项目依赖的 Python 执行 `python deploy/check_deploy.py --base-url http://127.0.0.1:18765 --expect base`，已启用模型时将 `base` 改为 `asr`。

在 ECS 上保存服务器端验证输出。已启用模型时同样将 `base` 改为 `asr`。

```bash
sudo bash /opt/io-rae/current/deploy/verify_ecs.sh base
systemctl is-active io-rae.service
systemctl is-enabled io-rae.service
sudo journalctl -u io-rae.service -n 30 --no-pager
```

报错时，分辨是服务没有启动、隧道没建立、还是网页摘要与样例不符。服务不再需要运行时可使用 `sudo systemctl disable --now io-rae.service`。ECS、磁盘和公网 IP 是否保留，应按课程验收时间和账单分别确认。

## 云端仍需确认

控制台是否已有实例、代金券适用范围、实际公网 IP 和 SSH 登录身份，以及助教是否要求可独立访问的公开地址。应以实际 ECS 的验证输出和浏览器结果作为部署证据。
