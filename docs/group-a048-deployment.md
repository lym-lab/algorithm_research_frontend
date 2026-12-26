# A048 组部署与接口

## 本地启动

从干净 checkout 和 GitHub Release 开始，按[根目录 README 第 5、6 节](../README.md#5-环境与安装)安装 Python、PyTorch 与前端依赖。准备脚本校验并组装以下文件。保留两个终端，分别运行 8787 推理服务与 8790 课程网关，即可在无 GPU 的工作站独立运行。

```text
models/paperfast-119/report/
├── ema.pt、model.json、model.py、xattnmark_repro/    GitHub Release
├── metadata.json                                    课程仓库的校准配置
├── results/                                         Table 1、4、6、7
└── samples/xattnmark_audio/                          input.wav、output.wav、report.json
```

本地验收时先检查 `http://127.0.0.1:8787/healthz`，再打开 [A048 组方法页](http://127.0.0.1:8790/#/methods/group_a048_xattnmark_audio)，用内置样例写入 2026，下载 WAV 和 JSON，把 WAV 上传到仅检测模式核对回读。开发时运行 `npm run dev -- --port 5173 --strictPort`。8790 网关允许 `http://127.0.0.1:5173` 和 `http://localhost:5173` 页面访问接口与下载结果。

## 云端访问

华为云 ECS 上的课程页面和推理服务均使用回环地址。已有权限的用户先在华为云控制台启动 ECS，再建立 SSH 隧道：

    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8790:127.0.0.1:8790 <SSH用户>@<ECS公网IP>

保持 SSH 窗口开启，打开 [A048 组方法页](http://127.0.0.1:8790/#/methods/group_a048_xattnmark_audio)。课程方法的接口地址固定使用本机 8790。如果该端口已被本地实例或旧隧道占用，先结束对应进程再建立隧道。公网 IP 与账号由小组授予有权限的演示者。

正式模型的云端验收记录包含 identity 阈值、输入和输出分数、独立回读、0.5 倍强度、文件下载与案例图表。 [华为云验收记录](../assets/group-a048/evidence/cloud-acceptance.json)

## 在已有华为云环境更新课程页面

推理服务 xattnmark-demo.service 已部署，监听 127.0.0.1:8787。以服务器上具备部署权限的账户在该分支 checkout 的根目录构建与安装课程前端：

    npm install
    npm test
    npm run build
    sudo install -d /opt/xattnmark-course/algorithms/group_a048_xattnmark_audio
    sudo cp -r dist /opt/xattnmark-course/
    sudo install -m 0644 algorithms/group_a048_xattnmark_audio/gateway.py \
      /opt/xattnmark-course/algorithms/group_a048_xattnmark_audio/gateway.py
    sudo install -m 0644 algorithms/group_a048_xattnmark_audio/xattnmark-course.service \
      /etc/systemd/system/xattnmark-course.service
    sudo systemctl daemon-reload
    sudo systemctl enable xattnmark-course.service
    sudo systemctl restart xattnmark-course.service

课程 systemd 单元依赖 `xattnmark-demo.service`。正式模型目录为 `/opt/xattnmark-demo/paperfast-119/report`。将 Release 解压出的模型文件与本仓库的校准配置、四张结果表、样例组装在同一个目录，步骤见根目录 README。服务需调用本仓库的 `inference_service.py`，它会拒绝加载与校准配置来源不一致的导出包。云端部署同步更新两项服务，核对 `/healthz` 的模型名、EMA SHA-256 与 `identity_threshold=0.9938837289810181`。 [课程部署单元](../algorithms/group_a048_xattnmark_audio/xattnmark-course.service)

检查云端服务：

    systemctl is-active xattnmark-demo xattnmark-course
    curl -fsS http://127.0.0.1:8787/healthz
    curl -fsS http://127.0.0.1:8790/methods/group_a048_xattnmark_audio.json
    journalctl -u xattnmark-course -n 50 --no-pager

## HTTP 接口

POST /api/xattnmark/process 接收 multipart/form-data：

| 字段 | 内容 |
| --- | --- |
| input_file | 一份符合格式限制的 WAV |
| method_id | group_a048_xattnmark_audio |
| parameters | JSON 字符串，如 {"mode":"embed","message":2026,"reduced_strength":true}。reduced_strength 可省略；默认关闭（1.0 倍），开启为 0.5 倍，仅写入时生效。 |

例如，先运行两项服务，再在仓库根目录执行：

    curl --fail-with-body \
      -F 'method_id=group_a048_xattnmark_audio' \
      -F 'parameters={"mode":"embed","message":2026}' \
      -F 'input_file=@public/samples/group_a048_xattnmark_audio/input.wav;type=audio/wav' \
      http://127.0.0.1:8790/api/xattnmark/process

成功返回 message 和 artifacts。每个结果含 kind、label、filename、url，将 url 按接口地址解析即可试听或下载。仅检测使用 {"mode":"detect"}。非法参数返回 400，文件过大返回 413，格式不符返回 422，模型暂不可用或繁忙返回 503。

结果最多在内存中保留 15 分钟，超过缓存容量时旧结果可能提前失效。关闭窗口或清空页面会释放浏览器引用，服务器已开始的请求可能继续执行。
