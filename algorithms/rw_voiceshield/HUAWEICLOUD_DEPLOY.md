# 华为云部署说明

本文档记录在华为云 ECS（Ubuntu 22.04）上部署 RW-VoiceShield Web 服务的具体步骤。

## 1. 服务器规格

- CPU 方案（本次实测配置）：华北-北京四，通用计算型 `x1.4u.8g`（4 vCPU / 8 GiB 内存），Ubuntu 22.04 64bit，40 GiB 系统盘，按流量计费弹性公网 IP（10 Mbit/s）。不依赖显卡，自动使用 CPU 推理，短音频约 3 秒，10 秒音频约 16 秒。
- GPU 方案（可选）：如选用带 T4/V100 的 GPU 实例，推理可缩短至 1–2 秒。

## 2. 安全组配置

进入华为云控制台 -> 弹性云服务器 ECS -> 目标实例 -> 安全组 -> 入方向规则，确认已放行：

- TCP `22`（SSH 登录）
- TCP `7860`（Web 服务端口，源地址 `0.0.0.0/0`）

## 3. 部署步骤

SSH 登录服务器后执行：

```bash
git clone https://github.com/GFDDFDGHJ/RW-VoiceShield-Course.git
cd RW-VoiceShield-Course
```

从百度网盘下载 `RW-VoiceShield_weights.zip`（链接见 `README.md`，提取码 `hjxw`）并上传至服务器解压，确保 `./weights/` 目录完整，随后运行部署脚本：

```bash
chmod +x deploy_huaweicloud.sh
./deploy_huaweicloud.sh
```

脚本会自动安装系统依赖（`libsndfile1`、`ffmpeg`、`fonts-wqy-zenhei` 等）、创建 `.venv`、在无 GPU 时自动安装 CPU 版 PyTorch、校验权重并后台启动服务。

如需用 Docker 运行：

```bash
docker build -t rw-voiceshield:latest .
docker run -d --name voiceshield -p 7860:7860 -v $(pwd)/weights:/app/weights rw-voiceshield:latest
```

## 4. 验证与管理

```bash
# 健康检查
curl http://127.0.0.1:7860/api/health

# 查看运行日志
tail -f server.log

# 停止服务
fuser -k 7860/tcp
```

浏览器访问 `http://<弹性公网IP>:7860/` 即可使用。
