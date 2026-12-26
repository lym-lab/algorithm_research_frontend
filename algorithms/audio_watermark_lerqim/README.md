# 音频盲水印算法服务

本目录为“音频盲水印：DWT-DTMT-MLNCML 与 LER-QIM”方法的独立算法服务代码，零第三方依赖。

## 运行

要求 Node.js ≥ 20。

```bash
node server.mjs
# 默认监听 http://0.0.0.0:3000
```

也可指定端口：

```bash
PORT=3000 HOST=0.0.0.0 node server.mjs
```

## 平台接口

方法配置位于本组仓库的：

```text
public/methods/audio_watermark_lerqim.json
```

接口地址：

```text
POST /platform/process
```

请求为 `multipart/form-data`：

- `audio`：WAV 文件；
- `method_id`：`audio_watermark_lerqim`；
- `parameters`：JSON 字符串。

参数：

```json
{
  "algorithm": "improved",
  "watermark_text": "JFK-2026",
  "key": "course-demo-key",
  "frame_length": 512,
  "dwt_levels": 4,
  "delta": 0.2,
  "log_ratio_step": 0.45
}
```

成功时返回：

```json
{
  "message": "水印处理完成，盲提取与 CRC-16 校验通过。",
  "artifacts": [
    { "kind": "audio", "label": "水印音频", "filename": "watermarked.wav", "url": "/artifacts/.../watermarked.wav" },
    { "kind": "json", "label": "提取验证报告", "filename": "watermark_report.json", "url": "/artifacts/.../watermark_report.json" }
  ]
}
```

## 其他接口

- `/api/embed`、`/api/extract`、`/api/attack`：项目自带 Web/CLI 接口；
- `/api/experiments`：预置实验数据。

## 验证

```bash
node cli.mjs verify
```

六项核心检查全部通过。实验原始数据见 `results/experiment-results.json` 与 `results/large-validation-results.json`。
