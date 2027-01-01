# 华为云部署指南

本方法为纯 CPU 服务，部署到华为云 ECS 后，前端可跨机器调用。
以下步骤在华为云北京四/广州任一区域均适用。

## 1. 购买 ECS

控制台 → 弹性云服务器 ECS → 购买：

- 计费模式：按需计费（新用户可先领免费试用）
- 规格：2 vCPU / 4 GB 内存（最小可用规格；ANE 推理足够，
  PGD 模式会慢，仅作演示）
- 镜像：Ubuntu 22.04 Server 64bit
- 系统盘：40 GB
- 网络：分配弹性公网 IP（EIP），带宽按流量计费即可

## 2. 安全组放行端口

控制台 → 弹性云服务器 → 安全组 → 入方向规则，添加：

| 协议 | 端口 | 来源 | 用途 |
| --- | --- | --- | --- |
| TCP | 22 | 0.0.0.0/0 | SSH |
| TCP | 8300 | 0.0.0.0/0 | 算法接口 |

## 3. 上传代码与权重

在本机（Git Bash）执行，把 IP 换成弹性公网 IP：

```bash
scp -r algorithms/liu_anti_reference root@IP:~/
# ANE 权重不随 Git 提交，单独上传（约 82 MB）
ssh root@IP "mkdir -p ~/liu_anti_reference/outputs"
scp AntiReference/outputs/ane.pt root@IP:~/liu_anti_reference/outputs/
```

权重也可以从百度网盘在服务器侧下载，README 第 5 节有链接。

## 4. 服务器上安装并启动

```bash
ssh root@IP
apt update && apt install -y python3-pip python3-venv
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -i https://repo.huaweicloud.com/repository/pypi/simple \
    torch diffusers huggingface_hub numpy pyyaml matplotlib \
    fastapi "uvicorn[standard]" pillow python-multipart

cd ~/liu_anti_reference
export HF_ENDPOINT=https://hf-mirror.com   # 首次运行下载 tiny-SD 用

# 先验证一次保护流程（会下载 tiny-SD，约 1-2 分钟）
python live_demo.py

# 后台常驻启动服务
nohup python server.py --host 0.0.0.0 --port 8300 \
    --public-url http://IP:8300 > server.log 2>&1 &
```

## 5. 验证

```bash
# 服务器本地
curl http://127.0.0.1:8300/docs
# 本机浏览器或 curl（把 IP 换成公网 IP）
curl http://IP:8300/docs
curl -X POST http://IP:8300/process \
  -F "input_file=@public/samples/liu_anti_reference/input_1.png" \
  -F "method_id=liu_anti_reference" \
  -F 'parameters={"mode":"ane","strength":0.05}'
```

能返回 protected.png 和 report.json 的下载地址即部署成功。
随后把方法配置 `public/methods/liu_anti_reference.json` 的
`adapter.endpoint` 改为 `http://IP:8300/process`，前端即可走云端。

## 6. 费用与清理

- 按需计费 ECS 不用时在控制台"关机不计费"或释放，避免持续扣费。
- 结果文件在服务器 `~/liu_anti_reference/server_files/`，
  定期删除即可；`server.log` 可查看运行记录。
