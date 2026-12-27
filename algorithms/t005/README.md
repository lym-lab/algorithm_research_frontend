# 跨模态水印嵌入、语音恢复与篡改定位

[项目首页](../../README.md) · [三个试听样例](../../README.md#跨模态水印) · [训练说明](training/README.md) · [论文](https://www.isca-archive.org/interspeech_2025/kim25e_interspeech.html) · [CMW_SAVF](https://github.com/EuroMinyoung186/CMW_SAVF)

```text
algorithms/t005/
├── cmw.py                  六个可逆模块、音频编码器和推理
├── media.py                音画对齐、编解码、差异分数和时间轴
├── watermark.py            命令行入口
├── service.py              课程平台的 HTTP 接口
├── check_service.py        样例请求、结果下载和定位检查
├── check_models.py         训练快照与推理权重校验
├── weights.sha256          默认推理模型的 SHA256
├── scripts/export_weights.py
└── training/
    ├── prepare_hdtf.py     训练清单、PCM 和测试编号
    ├── train.py            HDTF 训练和断点恢复
    ├── test_train.py       采样、掩码、损失与梯度测试
    ├── configs/            三组掩码实验配置
    └── training.json       步数、覆盖率和快照摘要
```

## 环境与权重

以下命令在仓库的 `algorithms/t005/` 下运行。Linux 或 WSL2 需要 FFmpeg 和 FFprobe，编码器需支持 libx264、libx264rgb、AAC。本地 CPU 验证使用 Python 3.11、PyTorch 2.9.0、NumPy 1.26.4、Matplotlib 3.8.0。检查快照和重新导出时需要 PyTorch 的 `safe_globals` 接口。

```bash
sudo apt-get install -y ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-service.txt
ffmpeg -hide_banner -encoders | grep -E 'libx264|aac'
```

[`T005_models.zip`](https://pan.baidu.com/s/1xS0teUuIHLB9Dfuib4_XOg?pwd=jixq) · 提取码 `jixq` · [校验与解压](../../README.md#模型下载)。把权重包解压到仓库根目录，或将 `T005_MODELS` 设为下图中 `t005` 目录的绝对路径。仅运行嵌入与恢复时只需要 NPZ。

```text
models/t005/
├── weights/t005_facial.npz
└── training/runs/
    ├── matched160_facial/latest.pt
    ├── matched160_random/latest.pt
    └── matched160_none/latest.pt
```

## 处理视频

输入为带音轨的 MP4，0.4–12 秒、最大 24 MiB、最长边不超过 4096 像素。音轨与视频起点相差不超过一帧。视频统一缩放至 256 × 256、25 fps，音频转为 16 kHz 单声道。每次运行需指定新的输出目录。

```bash
python watermark.py embed ../../public/samples/t005_embed/source.mp4 marked --codec web
python watermark.py recover marked/protected.mp4 control
python watermark.py recover ../../public/samples/t005_recover/changed.mp4 restored
```

命令行默认 `--codec rgb`，无损保留 RGB 画面，音轨为 AAC。网页默认 `web`，使用 H.264 和 YUV 4:2:0，便于播放。有损转码可能削弱水印。两条命令都可加 `--device cuda` 使用支持 CUDA 的环境。

`control/` 对应未改动音轨的对照组。`restored/` 包含从画面重建的 `recovered.wav`、按 10 ms 标注的 `timeline.png` 和逐窗分数 `intervals.json`。分数为 1 减余弦相似度。分数达到 0.508 的连续窗口合并为左闭右开的秒数区间。该阈值适用于当前面部掩码模型与 MP4 音轨。

复建替换样例时直接复制带水印的视频流，仅重新编码音轨。`replacement.wav` 是实验说明页中已替换的完整五秒合成音轨。

```bash
ffmpeg -i marked/protected.mp4 -i ../../public/samples/t005_recover/replacement.wav \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 128k -movflags +faststart changed.mp4
python watermark.py recover changed.mp4 replay
```

## 本地服务

```bash
python -m uvicorn service:app --host 127.0.0.1 --port 8765 --workers 1
```

[健康状态](http://127.0.0.1:8765/health)返回权重摘要和两个方法 ID。运行根目录的前端后，进入[嵌入页面](http://127.0.0.1:5173/#/methods/t005_embed/process)或[恢复页面](http://127.0.0.1:5173/#/methods/t005_recover/process)。公网版共用[服务入口](http://139.9.39.125/)，健康检查为 [/cmw/health](http://139.9.39.125/cmw/health)，两个方法均提交到 `http://139.9.39.125/cmw/api/process`，结果链接以 `http://139.9.39.125` 为基准解析。

```bash
curl -fsS http://127.0.0.1:8765/api/process \
  -F 'method_id=t005_embed' -F 'parameters={"codec":"web"}' \
  -F 'input_file=@../../public/samples/t005_embed/source.mp4;type=video/mp4'
curl -fsS http://127.0.0.1:8765/api/process \
  -F 'method_id=t005_recover' -F 'parameters={}' \
  -F 'input_file=@../../public/samples/t005_recover/changed.mp4;type=video/mp4'
```

返回 `artifacts` 中的相对地址以 `http://127.0.0.1:8765` 为基准。一次只处理一个请求，忙时返回 429。取消等待后计算可能继续。处理结束后释放临时目录，最近四次结果保存在内存，30 分钟后不可下载，后续访问或新任务触发清理。重启服务后全部失效。

## 训练与验证

原始视频的来源和预处理见 [HDTF 数据说明](training/README.md#整理-hdtf)。训练需自行准备原视频及分组名单，按[训练说明](training/README.md)安装作者网络和掩码依赖。三组模型分别采用面部、随机和无掩码训练，均为 10,000 步。训练输出在本目录的 `training/runs/`，与外置的原始快照分开。

```bash
python training/test_train.py
python check_service.py
python check_models.py
python scripts/export_weights.py ../../models/t005/training/runs/matched160_facial/latest.pt --output exported/t005_facial.npz
```

前两条分别使用合成张量和配套的五秒视频，接口检查通过进程内客户端运行。后两条需要外置快照。导出脚本仅接受训练记录中指定的面部掩码快照，校验导出的 NPZ 摘要。自行重训的模型需要另行验证权重和定位阈值。

[实验页](../../public/t005.html)的四组结果来自原始实验材料。跨数据集实验另涉及 [Vimeo-90K](https://toflow.csail.mit.edu/) 与 [FMA](https://github.com/mdeff/fma)，这两项不参与本目录的三组掩码训练。附件没有包含四表复算脚本、逐条分数、改唇及音色克隆模型，当前测试只覆盖训练逻辑、权重与样例推理。
