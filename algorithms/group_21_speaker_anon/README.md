# 算法代码与接口说明（group_21_speaker_anon）

完整复现工程与训练/推理代码见源码仓库：https://github.com/13935788333/prosody-cloning-repro

本目录附平台接入适配层的参考实现 `platform_server.py`。

## 1. 源码结构（详见源码仓库）

```text
code/                  复现与推理代码（含 ESPnet2 ASR、ECAPA-TDNN SV、GAN、FastSpeech2/HiFiGAN）
code/patches/          针对上游的修复补丁（含 GAN 反归一化修复）
code/speaker-anonymization/gradio_app.py  线上 Gradio 服务（模型常驻、infer() 推理入口）
reproduce/             环境与复现脚本
results/csv            评测结果（EER / PER / WER / F0 / cosine）
results/audio_samples  示例音频
```

## 2. 平台接口契约（/process）

平台会向方法配置中的 `adapter.endpoint`（当前为 `http://1.92.108.183:7860/process`）发送：

- 方法：`POST`，`multipart/form-data`
- 字段：
  - `audio`：素材文件
  - `method_id`：`group_21_speaker_anon`
  - `parameters`：JSON 字符串，例如 `{"offset_mode":"80_120"}`
- 返回（HTTP 200）：

```json
{
  "message": "匿名化完成",
  "artifacts": [
    {
      "kind": "audio",
      "label": "匿名化语音",
      "filename": "xxxx.wav",
      "url": "http://1.92.108.183:7860/files/xxxx.wav"
    }
  ],
  "info": "音素序列、余弦距离、嵌入范数、时长等诊断信息"
}
```

失败时返回非 2xx 且 `{"error": "可理解的错误说明"}`；接口已开启 CORS 允许跨域，结果文件地址可跨域下载。

## 3. 适配层实现（platform_server.py）

线上适配服务 `platform_server.py`（随本目录提供）在**不重写模型**的前提下实现上述契约：

- 通过 `import gradio_app` 复用其 `load_all_models()` 与 `infer(audio_path, offset_mode)`，模型**只加载一次**；
- `POST /process` 接收 multipart，把 `offset_mode`（select 值）映射到 5 档偏移，调用 `gradio_app.infer`，写出 WAV，返回 `artifacts`；
- 使用线程锁保证推理**串行**（TTS 内部有共享状态，不能并发）；
- 通过 `gr.mount_gradio_app(app, demo, path="/")` 把原 Gradio 演示界面继续挂在根路径，`/process`、`/files`、`/health` 优先匹配。

关键片段：

```python
import gradio as gr
import gradio_app as ga

ga.load_all_models(device_id=0)          # 只加载一次
MODE_MAP = {"off":"off（关闭克隆）","none":"none（精确克隆）",
            "95_105":"95,105（±5%）","90_110":"90,110（±10%）","80_120":"80,120（±20%）"}

@app.post("/process")
async def process(audio: UploadFile = File(...), method_id: str = Form(...),
                  parameters: str = Form("{}")):
    mode = MODE_MAP[json.loads(parameters)["offset_mode"]]
    result, info = ga.infer(saved_audio_path, mode)   # 复用现有推理
    ...
```

部署方式（systemd 单元 `speech-anon`，工作目录需含 `models/`）：

```ini
[Service]
WorkingDirectory=/root/autodl-tmp
Environment=PUBLIC_BASE_URL=http://1.92.108.183:7860
ExecStart=/root/miniconda3/envs/anon/bin/python -m uvicorn platform_server:app --host 0.0.0.0 --port 7860 --workers 1
Restart=always
```

## 4. 运行注意

- 当前对外为 **HTTP**（`http://1.92.108.183:7860`）。本地 `http://localhost` 前端可直接调用；若前端部署在公网 **HTTPS** 页面，需为该地址配置 HTTPS 反向代理，避免混合内容拦截。
- 算法运行依赖 **GPU 服务器开机**；重启后约 2–3 分钟完成模型加载（systemd `Restart=always` + `enable`）。
- 上传文件名仅作元数据，避免拼接执行命令。
- 结果文件需允许跨域下载，且指向真实可读取的地址。
