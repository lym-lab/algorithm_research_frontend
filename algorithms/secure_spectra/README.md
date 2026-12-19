# SecureSpectra 算法说明

A006 组 SpeechSig 算法代码，对应方法 ID `secure_spectra`。本文说明代码结构与离线运行方式；完整的组内信息、部署地址与实测结果见[仓库根目录 README](../../README.md)。

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `service.py` | FastAPI 服务，提供 `/health`、`/process`、`/files/{job}/...` |
| `infer.py` | 单文件离线推理脚本，输出 `original.wav`、`signed.wav`、`mel.npz` |
| `requirements.txt` | Python 依赖版本 |
| `download_weights.py` / `download_weights.sh` | 从作者官方仓库下载权重并校验 SHA-256 |
| `SecureSpectra-main/libri_experiments/` | 作者 `SignatureNet`、`VerifierNet` 模型源码 |
| `DEPLOY-HUAWEI.md` | 华为云 ECS 部署、Nginx 与 systemd 配置说明 |
| `LICENSE` | 作者项目的 CC BY-NC 4.0 许可证 |

## 快速运行

```bash
cd algorithms/secure_spectra
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_weights.py
uvicorn service:app --host 127.0.0.1 --port 8000
```

另开终端验证：

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/process \
  -F "audio=@../../public/samples/secure_spectra/original.wav;type=audio/wav" \
  -F "method_id=secure_spectra" \
  -F 'parameters={"mode":"sign"}'
```

离线推理：

```bash
python infer.py ../../public/samples/secure_spectra/original.wav --output outputs
```

`infer.py` 用于本地实验，频谱反演路径与 `service.py` 的分块重建不同；平台接口以 `service.py` 为准。

## 实现要点

- 作者在 `models.py` 中将消息张量写死到 `cuda:0`，本实现通过替换 `models.replicate_and_concat`，在输入所在设备上生成固定的 32 位交替消息 `[1, 0] * 16`，从而支持 CPU 推理。
- `service.py` 对输入 WAV 重采样到 24 kHz 单声道并截取前 5.44 秒；梅尔频谱按片段归一化到 `[0, 1]`。
- 签名频谱先按 4 帧分块执行 `mel_to_stft`，再拼接幅度谱并运行 Griffin-Lim（32 次迭代）重建 WAV；该分块逻辑用于规避整段反演的内存问题，必须保留。
- `verify` 模式只计算输入频谱的签名响应评分，不做签名有效性判定。
- 服务为单实例推理，使用信号量限制并发；结果目录默认为 `./results`，文件保留 1 小时，并在后续请求时清理过期目录。

## 权重

权重未提交到仓库。`download_weights.py` 与 `download_weights.sh` 从作者官方仓库
`https://github.com/UTAustin-SwarmLab/SecureSpectra` 的 `main` 分支下载以下文件，并校验 SHA-256 与文件大小。下载器依次尝试 `raw.githubusercontent.com`、jsDelivr CDN 和 GitHub API；某些网络环境访问 `raw.githubusercontent.com` 可能超时，脚本会自动切换到后续地址。也可以手动从作者仓库下载后放到 `SecureSpectra-main/libri_experiments/`：

| 文件 | 大小 | SHA-256 |
| --- | --- | --- |
| `best_model_sign_libri.pt` | 1,922,346 字节 | `d41f844cb4da4e99d498e5b80e636c05494ae716188798e0f43499bd4eea2a6e` |
| `best_model_verify_libri.pt` | 1,598,418 字节 | `c8e1ec3f15ed53da38894e3c0e07689f960f9f2b5d7ca9df9d206823ca93dd47` |

权重来源提交：[`c44b34d`](https://github.com/UTAustin-SwarmLab/SecureSpectra/commit/c44b34d3bf2e9e41bd44789114f42694c9551b09)。权重仅限非商业课程学习使用，许可证见 `LICENSE`。
