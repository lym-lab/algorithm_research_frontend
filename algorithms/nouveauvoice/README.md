# NouveauVoice 算法代码说明

本目录是 NouveauVoice 课程级复现的核心算法与平台适配代码，供 `public/methods/nouveauvoice.json` 配置的方法 `nouveauvoice` 使用。

## 目录

```text
app.py                         Gradio 演示前端
api_server.py                  FastAPI + Gradio 同端口服务，提供 /process、/health、/files
requirements.txt               Python 依赖
configs/cosyvoice2_vc.yaml     CosyVoice2 语音转换配置
nvae/model.py                  8 组层级 NVAE 与伪说话人生成
nvae/metrics.py                余弦、Top-5、MMD、PCA 指标
pipeline/embeddings.py         CAM++ 提取 192 维说话人 embedding
pipeline/cosyvoice_backend.py  CosyVoice2 Flow / HiFT 语音转换后端
pipeline/service.py            生成、转换、指标汇总的总调度
scripts/extract_embeddings.py  批量提取 embedding
scripts/train_nvae.py          训练 NVAE
scripts/evaluate_nvae.py       生成 N=0…8 匿名强度曲线
scripts/export_case_audio.py   导出 3 个验证案例
scripts/run_validation.py      CAM++ / ECAPA / Whisper 小规模验证
assets/                        演示音频与中性 prompt（不含模型权重）
results/                       已提交的指标与验证结果（运行时输出仍写入 outputs/）
```

## 核心流程

```text
输入 WAV
  -> CAM++ 提取原说话人 192 维 embedding
  -> NVAE 用先验替换前 N 组潜变量，生成伪说话人 embedding
  -> CosyVoice2 Flow / HiFT 使用伪说话人 embedding 转换语音
  -> 输出匿名 WAV
  -> CAM++ 重新提取输出 embedding，计算余弦指标
```

## HTTP 接口

`api_server.py` 在 7862 端口同时提供：

- `GET /`：Gradio 演示页面
- `GET /health`：健康检查
- `POST /process`：平台调用接口，请求为 `multipart/form-data`：
  - `audio`：WAV 文件
  - `method_id`：固定为 `nouveauvoice`
  - `parameters`：JSON 字符串，例如 `{"strength":6,"seed":42}`
- `GET /files/<filename>`：返回生成的匿名 WAV 与指标 JSON

成功响应示例：

```json
{
  "message": "匿名语音生成完成：强度 N=6，随机种子 42。",
  "artifacts": [
    {
      "kind": "audio",
      "label": "匿名输出语音",
      "filename": "anonymized_N6_seed42.wav",
      "url": "http://1.94.209.3:7862/files/nouveauvoice_xxxxxxxxxxxx.wav"
    },
    {
      "kind": "json",
      "label": "本次运行指标",
      "filename": "metrics_N6_seed42.json",
      "url": "http://1.94.209.3:7862/files/nouveauvoice_xxxxxxxxxxxx.json"
    }
  ]
}
```

## 本地启动

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export COSYVOICE_MODEL_DIR=/path/to/cosyvoice2
python api_server.py
```

也可以只启动 Gradio 页面：

```bash
python app.py
```

## 模型与数据

- CosyVoice2 运行权重来自 ModelScope `iic/CosyVoice2-0.5B`，本目录不提交权重文件。
- NVAE checkpoint `checkpoints/nvae_small.pt` 约 3.5MB，不随 PR 提交，可通过 `python scripts/train_nvae.py --epochs 80` 重新生成。
- LibriSpeech 数据与提取后的 `data/campplus_embeddings.npz` 不随 PR 提交，可通过 `scripts/extract_embeddings.py` 重新生成。

## 已知限制

- 本项目为课程级核心复现：CosyVoice2 单后端、40 位说话人 / 1000 条 embedding、3 案例 × 3 强度验证；
- 未包含 TFG 实验、论文完整 1000 条 EER/WER/UAR 评测与 FACodec 后端；
- 仅接收 WAV，推荐 3 至 8 秒，CPU 单条约 18 至 30 秒；
- 公网服务仅用于课程演示，无鉴权、无限流，结果文件保留至手动清理。
