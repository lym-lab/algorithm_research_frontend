# 后端接口

从项目根目录启动：

```powershell
uv run uvicorn backend.main:app --reload --port 8000
```

检查服务：

```powershell
curl.exe http://127.0.0.1:8000/api/health
```

查看接口文档：

```text
http://127.0.0.1:8000/docs
```

接口：

- `GET /api/health`
- `POST /api/encrypt`
- `POST /api/decrypt`
- `POST /api/experiment`

结果文件通过 `/files/{job_id}/{filename}` 提供访问。批量实验以外的中间文件会保存在 `backend/runtime/`，该目录已加入 `.gitignore`。

## 音频格式自动转换

接口接受常见音频格式，例如 WAV、OGG、MP3、M4A。上传后会自动转换为算法需要的格式：

- 秘密语音：单声道、8 kHz、PCM WAV。
- 载体语音：单声道、48 kHz、PCM WAV。

转换由 `imageio-ffmpeg` 提供 FFmpeg 执行，不需要手动安装系统版 FFmpeg。依赖安装命令：

```powershell
uv sync
```

## 命令行测试

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/encrypt `
  -F "secret_audio=@data/NOIZEUS/NOIZEUS/clean_noizeus/wav/sp01.wav" `
  -F "cover_audio=@data/USAC/Chorus.wav" `
  -F "map_name=logistic"
```
