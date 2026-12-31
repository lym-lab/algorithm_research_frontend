# algorithms/ 算法代码与环境

本组一个算法服务承载两个方法，目录按方法 ID 分开：

```text
algorithms/
├── server/                           算法服务：server_app.py（/process、/process_t8）、run_server.py（启动入口）
├── group_lcxzhy_f0_anonymization/        F0 合成说话人匿名化：f0anon/ 推理代码、run_demo.py 命令行入口、requirements.txt
├── t8_speaker_anonymization/         T8 语音匿名化：engine.py、conv_model.py、third_party/knn-vc/
└── README.md
```

权重不提交，运行前按 [docs/weights.md](../docs/weights.md) 放到各方法目录的 `models/` 与 `SA-toolkit/` 下。

## 装依赖

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# torch 与 torchaudio 成对安装，按机器选 CPU 或 GPU 轮子：
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/
# 或 GPU：pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r algorithms/group_lcxzhy_f0_anonymization/requirements.txt
```

`requirements.txt` 同时包含 F0 与 T8 的依赖（faster-whisper、piper-tts、speechbrain 等）。Linux 上也可以直接跑 `bash algorithms/group_lcxzhy_f0_anonymization/setup_env.sh`，它会建 `.venv`、装依赖并自检。

## 起服务

```bash
python algorithms/server/run_server.py            # 默认 127.0.0.1:8765
```

健康检查：`curl http://127.0.0.1:8765/health`。

## 命令行裸跑（不起服务）

```bash
cd algorithms/group_lcxzhy_f0_anonymization
python run_demo.py                 # 4 条自带样例，结果写 outputs/
python run_demo.py --cpu --input /path/to/your.wav
```

T8 没有单独的 CLI 入口，通过 `engine.anonymize(w, system=..., seed=...)` 调用，接口见 [docs/service_api.md](../docs/service_api.md)。
