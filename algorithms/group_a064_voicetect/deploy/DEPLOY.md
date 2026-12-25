# VoiceTect 算法服务部署清单（GPU 机 + 门面机）

本文对应目录：

```
service/
├── core.py                 # 算法核心（论文 Algorithm 1 的服务化封装）
├── main.py                 # FastAPI 接口层（按平台契约）
├── selftest.py             # 离线自检脚本
├── requirements.txt
├── .env.example            # 环境变量模板
└── deploy/
    ├── voicetect.service   # GPU 机 systemd unit
    └── nginx-voicetect.conf# 门面机 Nginx 站点配置
```

角色分工：

| 机器 | 内网 | 职责 | 端口 |
|---|---|---|---|
| 门面机 `ecs-9810` | 192.168.0.146 | Nginx：静态前端、`/results`、`/api` 反代、证书 | 80 / 443 |
| GPU 机 `ecs-f95a` | 192.168.0.70 | uvicorn：跑 VoiceTect，产物落本地 | 8000（仅内网） |

---

## 一、GPU 机：把代码放上去

Windows 本机打包上传（PowerShell，注意 `-J` 走门面机跳板）：

```powershell
# 只传 service 目录，别把 LJSpeech 数据集一起传
tar -czf "$env:TEMP\voicetect-service.tgz" -C "C:\Users\28939\Desktop\VoiceTect" service
scp -J root@119.3.178.132 "$env:TEMP\voicetect-service.tgz" root@192.168.0.70:/opt/voicetect/
```

GPU 机上解包：

```bash
mkdir -p /opt/voicetect && cd /opt/voicetect
tar xzf voicetect-service.tgz
mv service app          # 目录统一叫 app，systemd 里 WorkingDirectory 指向它
mkdir -p /opt/voicetect/results
ls -l /opt/voicetect/app
```

## 二、GPU 机：安装系统库与依赖

```bash
# libsndfile：soundfile 的底层依赖（wheel 一般自带，装上更稳）
apt install -y libsndfile1

# torch 已在前面装好，这里补齐服务侧依赖
/opt/voicetect/venv/bin/pip install -r /opt/voicetect/app/requirements.txt
```

安装完确认三个版本没跑偏：

```bash
/opt/voicetect/venv/bin/python -c "import numpy, torch, soundfile, torchcrepe, fastapi, uvicorn; print('numpy', numpy.__version__); print('torch', torch.__version__); print('soundfile', soundfile.__version__); print('fastapi', fastapi.__version__)"
```

`numpy` 必须是 `1.26.x`（不能是 2.x），`torch` 必须是 `2.3.1+cu121`。

## 三、GPU 机：离线自检（先别起服务）

```bash
cd /opt/voicetect/app
/opt/voicetect/venv/bin/python selftest.py /opt/voicetect/app/samples/input.wav --iters 10
```

预期：打印引擎配置 → 预热耗时（首次 30~70 s）→ 指标里 `conf_before` 明显大于 `conf_after`、`snr_db` 在 20~35 之间。

这一步通过，说明「读音频 → CREPE → 优化 → 写盘 → 指标」整条链在 T4 上是通的。**不要跳过它直接起服务**，否则首次请求会撞上预热与形状调优，看起来像接口超时。

## 四、GPU 机：配置并启动 systemd

```bash
cd /opt/voicetect/app
cp .env.example .env
vi .env      # 至少确认 DEVICE=cuda、PUBLIC_BASE_URL 或 PUBLIC_PATH_PREFIX 二选一

cp deploy/voicetect.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now voicetect
systemctl status voicetect --no-pager
journalctl -u voicetect -f      # 看到"预热完成"和 "Uvicorn running on http://0.0.0.0:8000" 即可
```

本机自测：

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

## 五、门面机：Nginx 接上

```bash
# 1) 静态目录
mkdir -p /var/www/platform /var/www/results
chown -R www-data:www-data /var/www

# 2) 上传前端 dist（在 Windows 上执行）
#    npm run build 之后把 dist 内容推到 /var/www/platform
#    scp -r .\dist\* root@119.3.178.132:/var/www/platform/

# 3) 站点配置
cp /path/to/nginx-voicetect.conf /etc/nginx/sites-available/voicetect
ln -sf /etc/nginx/sites-available/voicetect /etc/nginx/sites-enabled/voicetect
rm -f /etc/nginx/sites-enabled/default        # 去掉默认站点，避免抢占 server_name
nginx -t && nginx -s reload
```

门面机自测内网直连（确认 GPU 机 8000 通）：

```bash
curl -s http://192.168.0.70:8000/health
```

> 若这里不通：先查 `sg-gpu` 是否放行 `8000 ← 192.168.0.0/16`，再查 GPU 机 `ss -lntp | grep 8000`。

## 六、联调：从外网打一次真实请求

在 Windows 本机（PowerShell）：

```powershell
curl.exe -s -X POST "http://119.3.178.132/api/process" `
  -F "input_audio=@C:\Users\28939\Desktop\VoiceTect\LJSpeech-1.1\wavs\LJ001-0019.wav" `
  -F "method_id=voicetect" `
  -F 'parameters={"epsilon_255":8,"iters":10,"lambda_stft":0.2}' | python -m json.tool
```

返回体应包含 `message` 与两条 `artifacts`，且 `url` 形如
`http://119.3.178.132/api/files/<task_id>/protected.wav`，浏览器能直接打开试听。

常见返回与含义：

| 状态 | body | 原因 |
|---|---|---|
| 200 | `artifacts` 2 条 | 正常 |
| 400 | `{"error": "音频时长 ... 超过上限"}` | 音频太长，截短或调 `MAX_AUDIO_SEC` |
| 413 | `{"error": "文件超过 20 MB"}` | 超限，或前端 Nginx 的 `client_max_body_size` 太小 |
| 415 | `{"error": "仅支持 WAV / FLAC / OGG / MP3"}` | 格式不支持（MP3 若解码失败请转 WAV） |
| 502 | Nginx 的 HTML 页 | GPU 服务没起 / 端口不对 / 安全组未放行 |
| 503 | `{"error": "算力队列已满 ..."}` | 前面有任务在跑，等一会儿重试 |
| 504 | Nginx 超时 | `proxy_read_timeout` 太小，或迭代数过高 |

## 七、前端接上

1. `algorithm_research_frontend` 里新增的 `public/methods/group_a064_voicetect.json` 的 `adapter.endpoint` 指向
   `http://119.3.178.132/api/process`（备案 + HTTPS 之后再换成 `https://24dpz.com/api/process`）。
2. `npm run build`，把 `dist` 推到 `/var/www/platform`。
3. 打开站点 → 方法集合里能看到「韵律扰动语音防护（VoiceTect）」→ 用样例或自己上传音频试跑。

## 八、运维要点

```bash
# 日志
journalctl -u voicetect -f
tail -f /var/log/nginx/voicetect.error.log

# 重启（改了 main.py / core.py 之后）
systemctl restart voicetect

# 结果占用
du -sh /opt/voicetect/results; ls /opt/voicetect/results | wc -l
```

- **结果保留 24 小时**，由服务自身清理（每 30 分钟扫一次），这一条已写进方法说明，符合平台要求。
- **单卡串行**：一次只跑一条，后来者排队；队列等待超过 600 s 返回 503。这是为了保护 T4，不是缺陷。
- **计费提醒**：GPU 机按需计费，联调完记得关机；关机后结果链接会失效，所以方法说明里写清了保留时长。
- **不要把 8000 暴露公网**：`sg-gpu` 只放行内网网段，任何"临时加个 0.0.0.0/0"的改动都会让接口直接裸奔。
