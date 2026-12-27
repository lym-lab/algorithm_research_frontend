# 算法代码说明 · 流式语音匿名化（第21组）

本目录为平台接入用的算法代码与脚本副本，核心模型依赖上游 StreamVoiceAnon Plus v0.2.0。

## 目录
| 文件 | 作用 |
| --- | --- |
| `platform_adapter.py` | **平台适配层**：把 `/anonymize` 二进制 wav 包装成平台 `/process` JSON 契约 |
| `batch_anon.py` | 批量匿名化（源×alpha 批量生成） |
| `build_from_hf_full.py` | 从 HF parquet 构建整句测试集 |
| `prep_testset.py` | 构建测试集 CSV |
| `compute_metrics.py` | 统一指标整合（SECS/EER/WER，join 出 combined CSV） |
| `metrics_eval.py` / `metrics_multiref.py` / `metrics_spk_sim.py` / `metrics_wer.py` | 各指标计算 |
| `measure_delay.py` / `measure_stream.py` | delay 与 RTF、流式首包/分块耗时测量 |
| `plot_figures.py` | 生成报告用图 |

> 模型权重（约 1.45GB，含 `dual_ar_delay_0_8.pth`、`campplus_cn_common.bin` 等）体积过大，**不纳入仓库**。已上传魔搭（ModelScope），可直接下载到 `pretrained_checkpoints/`：<https://modelscope.cn/models/L13935788333/stream-voice-anon>（`modelscope download --model L13935788333/stream-voice-anon --local_dir pretrained_checkpoints`）。

## 平台适配层接入（关键）
平台要求 `POST multipart/form-data → 返回 JSON {artifacts:[{kind,url}]}`。
现有 `/anonymize` 返回 `audio/wav` 二进制，二者契约不同，需要把 `platform_adapter.py` 接入你的 FastAPI 主程序：

1. 把 `platform_adapter.py` 放到算法服务根目录（与 `app.py` 同级）。
2. 在 `app.py` 末尾加两行（复用已加载的 `wrapper`，避免二次占显存）：
   ```python
   from platform_adapter import register_platform_routes
   register_platform_routes(app, lambda: wrapper, DEFAULT_REF)
   ```
3. 设置环境变量：
   ```bash
   export PUBLIC_BASE_URL="http://1.92.108.183:8000"   # 平台据此下载结果，必须公网可访问
   export PLATFORM_OUT_DIR="platform_outputs"
   ```
4. 重启服务，验证：
   ```bash
   curl -X POST "$PUBLIC_BASE_URL/process" \
     -F "method_id=group_21_stream_voice_anon" \
     -F 'parameters={"alpha":0.8,"delay":2}' \
     -F "src=@input.wav" -F "ref=@reference.wav"
   # 期望返回 {"message":"匿名化完成","artifacts":[{"kind":"audio",...,"url":"http://.../platform_files/xxx.wav"}]}
   ```

## 额外依赖（API/部署）
```
fastapi
uvicorn[standard]
python-multipart
paramiko
```
模型本体依赖见上游 `environment/requirements-inference.txt`。
