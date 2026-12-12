# A051 音频水印源码

本目录包含自行实现的频谱网络、NMR 损失、训练与选模、独立测试、音频推理和 HTTP 服务。环境、权重、结果与限制见[仓库根 README](../../README.md)。

|用途|入口|
|---|---|
|网络与音频链路|[`model.py`](nmr_watermark/model.py)、[`audio.py`](nmr_watermark/audio.py)|
|损失、训练与评价|[`psychoacoustics.py`](nmr_watermark/psychoacoustics.py)、[`training.py`](nmr_watermark/training.py)、[`evaluation.py`](nmr_watermark/evaluation.py)|
|推理与 HTTP|[`inference.py`](nmr_watermark/inference.py)、[`service.py`](nmr_watermark/service.py)|
|结果处理|[分析脚本](scripts/analyze_final.py)、[PEAQ 包装器](scripts/evaluate_peaq.m)、[案例绘图](scripts/plot_case.py)|
|验证|[算法测试](tests/)和[服务验证](scripts/validate_service.py)|

在本目录安装 `pip install -e .`，将正式权重解压到 `weights/`，运行 `python -m nmr_watermark.verify_weights weights/selected.json` 后启动 `python -m nmr_watermark.service --port 7862`。算法测试命令为 `python -m pytest -q`；训练和评价命令见 `python -m nmr_watermark.cli --help`。原始音乐、检查点及过程文件不随课程提交。
