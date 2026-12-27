# 情感保持语音匿名化（算法端）

复现论文 *Emotional Speech Anonymization: Preserving Emotion Characteristics in
Pseudo-speaker Speech Generation* 的工程化实现：ASR 转写 → ChatTTS 伪说话人合成 →
语速 / 音高 / 能量三级韵律迁移 → emotion2vec 情绪评估。

## 文件

| 文件 | 说明 |
| --- | --- |
| `emotional_voice_anonymizer.py` | 核心算法（也可 `python emotional_voice_anonymizer.py` 启动 Gradio 界面） |
| `server.py` | 课程平台 HTTP 接入服务（FastAPI） |
| `requirements.txt` | 依赖清单（Python 3.10 实测版本） |

## 环境安装

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install torch torchaudio        # 按 https://pytorch.org 选择平台版本
pip install -r requirements.txt
```

可选：安装 [ffmpeg](https://ffmpeg.org/download.html) 并加入 PATH，可支持更多输入格式；
未安装时 WAV/FLAC/OGG 仍可直接处理。

## 模型准备（权重不随仓库分发）

1. **ChatTTS 权重（必需）**：下载官方
   [2Noise/ChatTTS](https://huggingface.co/2Noise/ChatTTS)（或 ModelScope
   [AI-ModelScope/ChatTTS](https://modelscope.cn/models/AI-ModelScope/ChatTTS)）
   完整快照，放到本目录下的 `ChatTTS/` 文件夹，使其包含
   `asset/`、`config/`、`configuration.json`（约 2 GB）。
2. **faster-whisper small（自动下载）**：首次运行自动从 Hugging Face 下载
   `Systran/faster-whisper-small` 到本机缓存；国内网络可设置
   `HF_ENDPOINT=https://hf-mirror.com`。
3. **emotion2vec（自动下载）**：首次运行自动从 ModelScope 下载
   `iic/emotion2vec_base_finetuned`；下载失败时自动退化为规则法情绪评估，
   功能不中断。

## 启动 HTTP 服务

```bash
python server.py                 # http://127.0.0.1:8000
python server.py --port 8001     # 自定义端口
```

- `POST /process`：multipart 表单，字段 `source_audio`（音频文件）、
  `method_id`、`parameters`（JSON 字符串）。
- `GET /files/<run>/anonymized.wav`：结果下载；`GET /health`：健康检查。
- 参数（`parameters` 内）：

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `reference_emotion` | select：平静/开心/悲伤/生气 | 平静 | 本次朗读情绪标签 |
| `transcript` | text | 空 | 留空则自动 ASR 识别 |
| `seed` | integer | 42 | 伪说话人音色种子 |
| `pitch_strength` | number 0–1 | 1.0 | 音高轮廓迁移强度 |
| `rate_strength` | number 0–1 | 0.9 | 语速/停顿迁移强度 |
| `energy_strength` | number 0–1 | 0.9 | 能量包络迁移强度 |

首次请求需加载模型（约 1–2 分钟），模型就绪后每条 CPU 处理实测约 13 秒。
结果与报告写入本目录 `anonymizer_outputs/`（已被 .gitignore 排除）。

## 快速自测

```bash
curl -X POST http://127.0.0.1:8000/process \
  -F "source_audio=@your_audio.wav" \
  -F "method_id=emotional_speech_anonymization" \
  -F 'parameters={"reference_emotion":"生气","seed":42}'
```
