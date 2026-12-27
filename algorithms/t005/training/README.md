# 训练配置与掩码消融

[训练入口](train.py)共用一套抽帧、音频采样和噪声配置，三组只改变掩码。命令在 `algorithms/t005/` 下执行。[训练记录](training.json)包含权重摘要、训练参数和掩码覆盖率。

## 三组共同设置

- 98 个 HDTF 训练视频，25 帧/秒。每帧使用对应的 640 个 16 kHz 单声道采样点。一个嵌入块覆盖 40 ms，特征比较的窗口为 10 ms。
- 图像分辨率 256 × 256，RGB。6 个可逆块。批量 8，种子 10，10,000 步。Adam 学习率 0.0001，两个动量系数为 0.9 和 0.5。生成器梯度范数上限为 10。
- 水印、语音、画面和对比损失的权重依次为 10、10、0.1、1。三种重建损失取均值。三组保持相同的抽帧、音频与视频噪声设置。覆盖率按每组日志中记录的 800 帧计算。

| 组别 | 实际遮挡区域 | 已记录帧的平均覆盖率 |
| --- | --- | ---: |
| none | 不遮挡 | 0.00% |
| random | 每帧生成 1 至 3 个几何图形，宽高在 20 至 150 像素之间 | 15.50% |
| facial | 人脸检测框四周各扩 10 像素。未检测到人脸时不遮挡 | 28.98% |

组名按实际遮挡区域定义。分类依据是生成的掩码及日志。面部检测仅在训练时使用，网页推理无需安装人脸检测包。

## 无数据自测

```bash
.venv/bin/python training/test_train.py
```

[13 项 CPU 测试](test_train.py)涵盖采样一致性、掩码边界、损失权重、梯度传播和检查点恢复。测试仅使用合成张量与临时文件。

## 整理 HDTF

[HDTF 数据目录](https://github.com/MRzzm/HDTF/tree/main/HDTF_dataset)按来源列出视频链接、参考分辨率、讲话区间及人脸裁剪参数。视频需依照来源许可取得。按[作者的处理说明](https://github.com/MRzzm/HDTF#processing-of-hdtf-dataset)截取讲话区间并裁剪人脸，保留同步音轨。原视频分辨率改变时需重新核定裁剪区域。

**先划分原视频，再切片。** 同一原视频拆出的片段都归入同一侧。实验记录包含训练索引的 SHA256，未包含原始分组名单，无法从摘要还原每一条编号。重做原划分需取得当时的两份索引和相应片段。已有完整索引时可跳到[训练资源](#训练资源)。

### 片段与名单

自行组织数据时，准备 98 个训练原视频和 312 个不同的测试原视频编号。`DATA_ROOT` 为本机数据目录。以下文件名只说明格式。

```text
$DATA_ROOT/
├── clips/
│   ├── video_A_0_250.mp4
│   ├── video_A_250_500.mp4
│   └── video_B_0_125.mp4
├── train.txt
└── test_ids.txt
```

- `train.txt` 每行是一段视频相对于 `DATA_ROOT` 的路径，例如 `clips/video_A_0_250.mp4`。文件名以 `_数字_数字.mp4` 结尾，去掉这一部分得到原视频编号 `video_A`。切片数可以超过 98。训练按累计帧数采样，行序影响抽样结果。
- `test_ids.txt` 每行一个原视频编号，例如 `video_C`。不写路径、片段后缀或扩展名。两份名单用 UTF-8，无表头。
- 训练片段采用固定 25 帧/秒。数据加载器将图像缩放到 256 × 256。原始音频与画面从同一时刻开始，每帧对应 640 个采样点。缺音频或音轨偏移的片段需先修复。

下例把**已完成裁剪和区间截取**的一段素材转为固定帧率，其余片段按相同格式处理。保留有权使用的源文件，输出到新目录。

```bash
export DATA_ROOT="$PWD/data/hdtf"
mkdir -p "$DATA_ROOT/clips"
ffmpeg -n -i "$DATA_ROOT/cropped/video_A_0_250.mp4" \
  -map 0:v:0 -map 0:a:0 -vf fps=25 -c:v libx264 -pix_fmt yuv420p \
  -c:a aac -ar 16000 -ac 1 "$DATA_ROOT/clips/video_A_0_250.mp4"
```

### 生成索引

在 `algorithms/t005/` 下执行。[prepare_hdtf.py](prepare_hdtf.py) 使用 Python 3.11、FFmpeg 和 FFprobe，不需要 GPU。`--extract-pcm` 只为缺少 PCM 的片段提取音轨。如果已有与画面对齐的 16 kHz 单声道小端有符号 16 位 PCM，可省略这个参数。脚本只检查现有 PCM 的长度，无法从无文件头的 PCM 判断采样率或音画偏移。

```bash
python training/prepare_hdtf.py --root "$DATA_ROOT" \
  --train-list "$DATA_ROOT/train.txt" --test-ids "$DATA_ROOT/test_ids.txt" \
  --extract-pcm
```

脚本检查两组编号、视频帧率、可解码帧数和 PCM 长度。每段至少需要 `帧数 × 640 × 2` 字节的 PCM。索引写到下表约定的两个目录，已有索引时停止。`test312.json` 用于排除训练与测试重叠，不能代替篡改区间标注或生成论文四表。

## 训练资源

完整训练还需要 CUDA 环境、具备使用权的数据、作者网络和训练依赖。仓库不分发数据集和第三方上游源码。以下路径相对 `--root` 目录。`CMW_SAVF/` 需包含 `models/modules/Inv_arch.py`、`models/modules/Subnet_constructor.py`、`models/modules/common.py`、`models/network/builder.py`、`models/util.py` 和 `noise/video_noise/JPEG.py`。训练时使用独立环境，避免改变推理依赖。

| 资源 | 约定 |
| --- | --- |
| `CMW_SAVF/` | [作者仓库](https://github.com/EuroMinyoung186/CMW_SAVF)中的网络、变换和可微 JPEG 模块 |
| `hdtf-source-lists/cmw_train_index.json` | 按原有顺序排列的 `[[视频相对路径, 帧数], …]`。同一原始视频的片段命名为 `视频ID_数字_数字.mp4` |
| 训练视频旁的 `.pcm` 文件 | 同名的 16 kHz 单声道有符号 16 位小端 PCM。每个视频帧至少对应 640 个采样 |
| `T005_tables/test312.json` | 包含 312 条 `{"id": "视频ID"}` 的数组。代码检查测试视频与 98 个训练视频无交集 |
| 训练环境 | PyTorch、NumPy、OpenCV、作者项目依赖。人脸分支使用 face-recognition 1.3.0 与 dlib 19.24.6 |

下列命令使用[核对过目录和导入项的作者版本](https://github.com/EuroMinyoung186/CMW_SAVF/tree/5fa2da97d1d13bf7cd5e39cf6df6dae6486c9434)。原实验未记录作者仓库的提交号。已有原始训练环境时保留原版本，跳过克隆。

```bash
git clone https://github.com/EuroMinyoung186/CMW_SAVF.git "$DATA_ROOT/CMW_SAVF"
git -C "$DATA_ROOT/CMW_SAVF" checkout 5fa2da97d1d13bf7cd5e39cf6df6dae6486c9434
```

训练需使用 CUDA 版 PyTorch，另需匹配的 torchvision、BasicSR、NumPy、OpenCV。作者的网络模块导入了 `basicsr.archs.arch_util`。推理用的 `requirements.txt` 不包含完整训练环境。安装后可先检查导入和数据索引，以下命令不启动训练。

```bash
PYTHONPATH="$DATA_ROOT/CMW_SAVF:training" python - "$DATA_ROOT" <<'PY'
import sys
from pathlib import Path
import cv2
from train import read_index
from models.modules.Inv_arch import VSN
from models.modules.Subnet_constructor import subnet
from models.modules.common import DWT, IWT
from models.network.builder import MoCo
from models.util import stft_to_128x128_batch, istft_from_128x128_batch
from noise.video_noise.JPEG import DiffJPEG

rows, digest = read_index(Path(sys.argv[1]).resolve())
print(len(rows), sum(n for _, n in rows), digest)
PY
```

输出依次为训练片段数、总帧数和训练索引 SHA256。索引校验针对文件字节，改动路径、行序或 JSON 排版都会改变摘要。

### 训练命令

三组分别写入 `training/runs/` 下的独立目录。使用 `--resume` 或 `--probe-checkpoint` 时只加载可信的训练快照。

```bash
python training/train.py --root "$DATA_ROOT" --mask none   --name matched160_none   --feature-samples 160
python training/train.py --root "$DATA_ROOT" --mask random --name matched160_random --feature-samples 160
python training/train.py --root "$DATA_ROOT" --mask facial --name matched160_facial --feature-samples 160
```

训练时从 `$DATA_ROOT/CMW_SAVF` 加载作者代码。默认面部掩码使用 face-recognition，只有选择 `--face-detector s3fd` 时需要额外提供 `T005_tables/sources/Wav2Lip/` 和 `assets/t005-table-weights/Wav2Lip/s3fd.pth`。训练快照含优化器和随机数状态，恢复时仅加载可信文件。
