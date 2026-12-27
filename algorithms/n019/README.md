# 模型训练与评测

[`N019_models.zip`](https://pan.baidu.com/s/1xS0teUuIHLB9Dfuib4_XOg?pwd=jixq) · 提取码 `jixq` · [校验与解压](../../README.md#模型下载) · [项目说明](../../README.md) · [单文件推理](../../README.md#安装与运行) · [服务接口](../../README.md#http-接口)

以下命令在 `algorithms/n019/` 下执行，使用 Linux、Bash 和 Python 3.11。脚本默认从 `data/` 读取语料和清单，将训练与评测结果写入 `runs/`。目录配置见 [env.sh](scripts/env.sh)。

## 环境

### 系统依赖

以下命令以 Ubuntu 22.04 为例。Python 3.11 及其 venv 模块须已安装。训练和评测使用 Linux 的 Bash、符号链接及命令行工具；Windows 下可用 WSL 运行这些脚本。

```bash
sudo apt-get update
sudo apt-get install -y git curl unzip tar flac ffmpeg libsndfile1 build-essential
python3.11 --version
nvidia-smi
```

训练脚本默认开启 BF16。以下安装命令使用 CUDA 12.4 版 PyTorch，CPU 推理环境另见[项目首页](../../README.md#安装与运行)。

```bash
python3.11 -m venv .train
source .train/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e . -r requirements-train.txt -r service/requirements.txt httpx
source scripts/env.sh
export N019_ASSETS="$PWD/../../models/base" N019_DU_ASSETS="$PWD/../../models/du"
```

```bash
python -m pip check
python - <<'PY'
import torch, torchaudio, soundfile, transformers
print("torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("CUDA", torch.version.cuda, "visible GPUs", torch.cuda.device_count())
assert torch.cuda.is_available(), "CUDA device unavailable"
print(torch.cuda.get_device_name(0), "BF16", torch.cuda.is_bf16_supported())
PY
```

`torch.version.cuda` 显示 PyTorch 构建所用的 CUDA 版本。设备不可见时应先检查驱动及当前环境安装的 PyTorch 版本。默认声码器训练和 W-NT S 训练开启 BF16；仅做 CPU 推理时使用[根目录中的 CPU 安装命令](../../README.md#安装与运行)。

### 路径约定

| 变量 | 默认或示例路径 | 内容 |
|---|---|---|
| `N019_ASSETS` | `../../models/base` | HuBERT 与 K-means 码本 |
| `N019_DU_ASSETS` | `../../models/du` 或 `runs/du` | 三个时长模型、两个声码器、两套目标向量 |
| `N019_OFFICIAL_DATA` | `data` | 原始语料、单元、映射和 VPC 数据 |
| `N019_OFFICIAL_MODELS` | `models` | 第三方说话人、识别及音质模型 |
| `N019_OFFICIAL_RUNS` | `runs` | 训练检查点、匿名语音和评测结果 |
| `N019_VPC_DATA` | `data/vpc/data` | VPC 的 Kaldi 元数据目录 |

命令示例采用默认目录。改用外部数据盘时，可把 `data` 和 `runs` 链接到数据盘上的对应目录。直接改环境变量时，预处理命令里的相对路径也需同步调整。每个新终端都要重新激活虚拟环境、执行 `source scripts/env.sh` 并设置模型路径。

`../../models/` 是仓库根目录下的配套推理模型。当前目录下的 `models/` 存放训练与评测依赖的第三方模型。两者用途不同。

```text
data/corpora/
├── LibriSpeech/
│   ├── train-clean-100/
│   ├── train-clean-360/
│   └── test-clean/
└── LibriTTS/
    ├── train-clean-100/
    └── train-other-500/
models/
├── wpro/                       NT 特征提取与 W-NT 基础模型
├── vpc/exp/asv_orig/           ECAPA 特征提取与 E-VPC 基础模型
├── vpc/exp/asr_n019_local/     WER 的本地 ASR 模型
├── whisper-small/              WhiSQA 所需
└── mos/                        两个音质模型
```

[LibriSpeech](https://www.openslr.org/12/) 的 train-clean-100 用于训练时长预测器，train-clean-360 用于重训攻击器。[LibriTTS](https://www.openslr.org/60/) 的 train-clean-100 用于训练声码器，train-other-500 提供目标说话人。

[HuBERT](https://huggingface.co/facebook/hubert-base-ls960) 负责提取语音内容特征，[W-PRO](https://huggingface.co/Orange/Speaker-wavLM-pro) 与 [VPC 原声 ASV](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases) 分别提取 NT 与 ECAPA 向量。各模型从本地加载，需保留配置文件和配套代码。语料、外部模型和评测工具按各自的许可与访问条件获取。

### 前端静态文件

本地开发时由 Vite 提供页面，服务只处理推理请求。Linux 同机部署时，可在根目录执行 `npm run build`，将服务进程的 `N019_STATIC_DIR` 设为构建产物 `dist/` 的绝对路径。此时 `/` 提供前端页面，接口信息移至 `/api`，`/health` 和 `/process` 路径不变。

## 训练数据

### 语料下载与解包

两个数据源有同名压缩包，分别保存在 `downloads/LibriSpeech` 和 `downloads/LibriTTS`。下表为 OpenSLR 列出的压缩体积。四个包合计约 76.1 GiB，未计解压文件、单元缓存、模型检查点和各场景的匿名波形。下载慢时可在 [SLR12](https://www.openslr.org/12/) 或 [SLR60](https://www.openslr.org/60/) 选择同一文件的镜像。测试录音和 VPC 清单见[测试数据](#测试数据)。

| 来源 | 文件 | 压缩体积 | 使用阶段 |
|---|---|---:|---|
| LibriSpeech | [train-clean-100.tar.gz](https://www.openslr.org/resources/12/train-clean-100.tar.gz) | 5.9 GiB | 时长模型训练 |
| LibriSpeech | [train-clean-360.tar.gz](https://www.openslr.org/resources/12/train-clean-360.tar.gz) | 21.5 GiB | S 攻击器训练 |
| LibriTTS | [train-clean-100.tar.gz](https://www.openslr.org/resources/60/train-clean-100.tar.gz) | 7.2 GiB | 声码器训练和验证 |
| LibriTTS | [train-other-500.tar.gz](https://www.openslr.org/resources/60/train-other-500.tar.gz) | 41.5 GiB | 目标说话人库 |

下面每行解压一个分区，按实验需要选择。训练时长预测器和声码器不需要 LS360。用配套模型做单文件推理也不需要下载上述四个包。

批量匿名化要为每条源录音指定目标说话人。配套模型含两套说话人向量，未附两份批量 `targets.jsonl`。按本页命令重新生成映射时仍需 `train-other-500` 的录音清单。有与该模型匹配的映射时，可跳过该分区的下载和映射生成。

```bash
mkdir -p data/corpora
tar -xzf downloads/LibriSpeech/train-clean-100.tar.gz -C data/corpora
tar -xzf downloads/LibriTTS/train-clean-100.tar.gz -C data/corpora
tar -xzf downloads/LibriTTS/train-other-500.tar.gz -C data/corpora
# S 攻击器训练和多句实验使用
tar -xzf downloads/LibriSpeech/train-clean-360.tar.gz -C data/corpora
```

解压后，LibriSpeech 的文件层级为“分区 / 说话人 / 章节 / FLAC”，LibriTTS 为“分区 / 说话人 / 章节 / WAV”。清单生成器从目录名读取说话人编号。保留原有层级，避免把不同人的音频平铺到一个目录。

### 语料清单

[prepare_data.py](src/n019/prepare_data.py) 扫描音频目录，在 `data/manifests/` 下生成三份 JSONL 文件。每行对应一条录音，包含语句编号、说话人、音频路径和时长。

```bash
mkdir -p data/manifests data/train/{ls100,tts}
python -m n019.prepare_data --librispeech-train data/corpora/LibriSpeech/train-clean-100 \
  --libritts-train data/corpora/LibriTTS/train-clean-100 \
  --libritts-target data/corpora/LibriTTS/train-other-500 --out data/manifests
```

清单文件依次为 `librispeech_train_clean_100.jsonl`、`libritts_train_clean_100.jsonl` 和 `libritts_train_other_500.jsonl`。`data/manifests/dataset_summary.json` 记录扫描结果。只用配套模型做评测时，如果需要重新分配匿名目标，可以单独生成第三份清单，省去两个训练分区的扫描。

```bash
python - <<'PY'
from pathlib import Path
from n019.prepare_data import discover
from n019.manifest import write_jsonl
rows = discover(Path("data/corpora/LibriTTS/train-other-500"), dataset="libritts",
                split="train-other-500", speaker_position="third_from_end", id_prefix="tts500")
write_jsonl("data/manifests/libritts_train_other_500.jsonl", rows)
PY
```

### 离散单元

默认使用 `$N019_ASSETS/kmeans_k200.npz`。已有配套码本时直接运行下方的单元提取命令。

#### 训练集码本拟合（可选）

将 HuBERT 权重和配置放到 `models/base/hubert/`。以下命令仅使用 LibriSpeech 训练集，输出码本 `models/base/kmeans_k200.npz`。重新拟合后，单元编号的含义可能变化，训练与推理必须使用同一码本。

```bash
export N019_ASSETS="$PWD/models/base"
python -m n019.units --manifest data/manifests/librispeech_train_clean_100.jsonl \
  --hubert-model "$N019_ASSETS/hubert" --out "$N019_ASSETS" --fit-only --layer 6 --k 200 --device cuda
```

#### 提取单元与划分声码器数据

```bash
units() {
  python -m n019.units --manifest "$1" --out "$2" --hubert-model "$N019_ASSETS/hubert" \
    --codebook "$N019_ASSETS/kmeans_k200.npz" --layer 6 --k 200 --device cuda
}
units data/manifests/librispeech_train_clean_100.jsonl data/train/ls100
units data/manifests/libritts_train_clean_100.jsonl data/train/tts
python -m n019.split_manifest --input data/train/tts/unit_records.jsonl \
  --train-out data/train/tts/train.jsonl --dev-out data/train/tts/dev.jsonl --dev-fraction 0.05 --seed 20261102
```

[units.py](src/n019/units.py) 保存单元序列及 `unit_records.jsonl`。[split_manifest.py](src/n019/split_manifest.py) 按说话人划分声码器训练集和开发集。清单中的 `audio`、`codes_path` 分别指向音频和单元数组，迁移数据时也要更新这些路径。

### 训练集与开发集核对

声码器按说话人划分数据。[split_manifest.py](src/n019/split_manifest.py) 将说话人编号排序后用种子 20261102 打乱，取约 5% 的说话人作为开发集。语句数比例随各人的录音数量变化。`train.jsonl.split.json` 保存具体的分组信息。

时长预测器使用独立的 LibriSpeech 清单。[train.sh](scripts/train.sh) 默认不设置 `--validation-fraction`，因此时长模型训练 30 轮后导出最后一轮。声码器则根据开发集的 mel L1 选择模型。VPC 测试录音不参与这两类训练。

```bash
python - <<'PY'
import json
from pathlib import Path

folder = Path("data/train/tts")
def rows(name):
    with (folder / name).open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]
train, dev = rows("train.jsonl"), rows("dev.jsonl")
speakers = lambda records: {r["speaker"] for r in records}
assert train and dev and speakers(train).isdisjoint(speakers(dev))
ids = [r["id"] for r in train + dev]
assert len(ids) == len(set(ids)) == len(rows("unit_records.jsonl"))
for part, records in [("train", train), ("dev", dev)]:
    print(part, len(records), "utterances,", len(speakers(records)), "speakers")
    for record in records:
        for key in ("audio", "codes_path"):
            assert Path(record[key]).is_file(), record[key]
PY
```

### 说话人特征

训练时，时长模型和声码器分别使用对应训练语料的说话人向量。

```bash
for split in ls100 tts; do
  for kind in nt ecapa; do
    model="$PWD/models/wpro"
    if [[ "$kind" == ecapa ]]; then model="$PWD/models/vpc/exp/asv_orig"; fi
    dir="data/train/$split"
    python -m n019.extract_speakers --manifest "$dir/unit_records.jsonl" --model "$model" \
      --kind "$kind" --level speaker --device cuda --out "$dir/$kind"
    cp "$dir/$kind/${kind}_speaker_embeddings.npz" "$dir/$kind.npz"
  done
done
```

推理用的两套目标向量来自同一份 LibriTTS train-other-500 清单。每个说话人编号在两个库中各对应一个向量。下面的命令将它们写入 `runs/du/`，不改动配套模型。

```bash
mkdir -p runs/du
for kind in nt ecapa; do
  model="$PWD/models/wpro"
  if [[ "$kind" == ecapa ]]; then model="$PWD/models/vpc/exp/asv_orig"; fi
  python -m n019.extract_speakers --manifest data/manifests/libritts_train_other_500.jsonl \
    --kind "$kind" --model "$model" --level speaker --device cuda --out "runs/targets/$kind"
  cp "runs/targets/$kind/${kind}_speaker_embeddings.npz" "runs/du/${kind}_target_bank.npz"
done
```

## 训练与导出

```bash
for mode in pred nt ecapa; do bash scripts/train.sh duration "$mode"; done
for kind in nt ecapa; do bash scripts/train.sh vocoder "$kind"; done
```

[train.sh](scripts/train.sh) 调用 [duration.py](src/n019/duration.py) 和 [vocoder.py](src/n019/vocoder.py)。`orig` 使用原始单元时长，没有对应的时长预测器。

| 训练项 | 默认设置 | 导出文件，位于 `runs/du/` |
|---|---|---|
| 无条件时长 | 30 轮，无说话人输入 | `pred_duration.pt` |
| 条件时长 | 30 轮，NT 250 维或 ECAPA 192 维 | `nt_duration.pt`、`ecapa_duration.pt` |
| Unit HiFi-GAN | 28 帧片段，总 batch 16，最多 400,000 步 | `nt_vocoder.pt`、`ecapa_vocoder.pt` |

声码器每 5,000 步验证一次，按开发集 mel L1 保存权重。`N019_STEPS` 和 `N019_VALIDATION_INTERVAL` 分别控制总步数和验证间隔。默认单卡；双卡训练可运行 `N019_NPROC=2 bash scripts/train.sh vocoder nt`，总 batch 不变。

声码器的恢复文件保存在 `runs/vocoder/<类型>/last.pt`。达到单次时限后，原目录再次执行同一训练命令可继续训练。判断训练是否结束应查看实际步数，导出目录中出现权重只说明已有可用的验证结果。

[model_manifest.py](scripts/model_manifest.py) 加载五份模型，检查说话人向量的维度和编号，将模型、目标向量和训练所用码本的 SHA256 写入 `manifest.json`。以下环境变量将当前终端切换到自训模型。

```bash
export N019_DU_ASSETS="$PWD/runs/du"
python scripts/model_manifest.py "$N019_DU_ASSETS" --codebook "$N019_ASSETS/kmeans_k200.npz"
export N019_MODEL_MANIFEST="$N019_DU_ASSETS/manifest.json"
```

此后运行 `bash start.sh` 即可加载自训模型。切回配套模型时执行 `unset N019_MODEL_MANIFEST`，并恢复环境一节中的两个模型路径。

## 测试数据

[VoicePrivacy 2024](https://www.voiceprivacychallenge.org/docs/VoicePrivacy_2024_Eval_Plan_v2.1.pdf#page=5) 在 LibriSpeech `test-clean` 中选取了 `libri_test`。本实验按公开的注册与试验清单从原始 FLAC 整理音频。语句编号与 VPC 一致，未对组织方另发的音频包做逐字节比较。

### 下载清单

在 `algorithms/n019/` 下执行。使用空的 `data/vpc` 目录，避免混入旧路径或匿名输出。[VPC 2024 的 data.zip](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases/tag/data.zip) 还包含 LS360 清单。下面的校验值对应本项目使用的版本。

```bash
mkdir -p downloads/vpc downloads/LibriSpeech data/corpora data/vpc
curl -fL --retry 3 -o downloads/vpc/data.zip \
  https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases/download/data.zip/data.zip
echo '60c71b3f2f8ff8d7a35237cda7d92fb2f6f5f1f2cb5c89cb91fc511a699860f7  downloads/vpc/data.zip' | sha256sum -c - &&
  unzip -n downloads/vpc/data.zip -d data/vpc
```

### 整理测试录音

下面两种来源选一种。[prepare_libri_test.py](scripts/prepare_libri_test.py) 需要 Python 和 SoundFile。它按三份原始 `wav.scp` 取录音，检查编号、数量、采样格式和 `utt2dur` 时长，全部通过后才生成 `data/vpc/data/libri_test/wav/`。已有同名目录时会停止。

**从 LibriSpeech 构建。** 在 [OpenSLR 12](https://www.openslr.org/12/) 下载 `test-clean.tar.gz`（约 331 MiB）。不要用 LibriTTS 的同名压缩包。下载后，`1089-134686-0002` 对应的文件应为 `LibriSpeech/test-clean/1089/134686/1089-134686-0002.flac`。

```bash
curl -fL --retry 3 -C - -o downloads/LibriSpeech/test-clean.tar.gz \
  https://www.openslr.org/resources/12/test-clean.tar.gz
echo '32fa31d27d2e1cad72775fee3f4849a9  downloads/LibriSpeech/test-clean.tar.gz' | md5sum -c - &&
  tar -xzf downloads/LibriSpeech/test-clean.tar.gz -C data/corpora
python scripts/prepare_libri_test.py --test-clean data/corpora/LibriSpeech/test-clean
```

**已有原始 WAV。** 若已按 [VPC 官方流程](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/v2/01_download_data_model.sh) 取得 `libri_test.tar.gz`，解压后将音频根目录传给脚本。可保留压缩包内的层级，只放一份原始音频。

```bash
mkdir -p downloads/vpc/audio
tar -xzf downloads/vpc/libri_test.tar.gz -C downloads/vpc/audio
python scripts/prepare_libri_test.py --wav-dir downloads/vpc/audio
```

### 目录与样本数

```text
data/vpc/data/
├── libri_test/wav/        原始 WAV。合并清单写在上一级 libri_test/
├── libri_test_enrolls/    注册语音和 enrolls
├── libri_test_trials_f/   女性试验语音和 trials
├── libri_test_trials_m/   男性试验语音和 trials
└── train-clean-360/       官方 LS360 语句索引
```

`wav.scp` 每行记录语句 ID 和音频路径。测试清单中的相对路径以 `data/vpc/` 为基准。`utt2spk` 将语句映射到说话人，`spk2gender` 记录性别，`utt2dur` 记录秒数，`text` 是识别参考文本。`trials` 的每一行是一次身份验证配对，同一条录音可用于多次验证。

| 分区 | 录音数 | 验证配对数 |
|---|---:|---:|
| `libri_test_enrolls` | 438 | 注册端 |
| `libri_test_trials_f` | 734 | 11,744 |
| `libri_test_trials_m` | 762 | 9,906 |

### 生成测试集与 LS360 清单

[prepare_vpc_manifest.py](src/n019/prepare_vpc_manifest.py) 从三个原始测试分区合并语句，生成 `source.jsonl`。[prepare_test_index.py](src/n019/prepare_test_index.py) 校验 1,934 个语句 ID 和 40 名说话人，再为整个测试集生成 `libri_test/wav.scp` 等文件，供音质评测使用。重新生成原始清单时，程序跳过带实验后缀的匿名分区。

[prepare_train360.py](src/n019/prepare_train360.py) 读取 LibriSpeech 原始 FLAC，按说话人和章节生成语句编号，再与 VPC 的 `train-clean-360/wav.scp` 核对。缺失、多余或重复的语句都会导致检查失败。完整清单应包含 104,014 条语句、921 名说话人。只生成测试音频时，可跳过下方的 `prepare_train360` 和 LS360 元数据检查，并将后续循环的分区列表改为 `libri_test`。

```bash
units() {
  python -m n019.units --manifest "$1" --out "$2" --hubert-model "$N019_ASSETS/hubert" \
    --codebook "$N019_ASSETS/kmeans_k200.npz" --layer 6 --k 200 --device cuda
}
mkdir -p data/{libri_test,train-clean-360}
python -m n019.prepare_vpc_manifest --vpc-root data/vpc --subset libri_test --out data/libri_test/source.jsonl
python -m n019.prepare_test_index --source-manifest data/libri_test/source.jsonl \
  --output-dir data/vpc/data/libri_test
python -m n019.prepare_train360 --train-clean-360 data/corpora/LibriSpeech/train-clean-360 \
  --vpc-train-scp data/vpc/data/train-clean-360/wav.scp --out data/train-clean-360/source.jsonl
cat data/libri_test/source.jsonl.meta.json
cat data/train-clean-360/source.meta.json
```

### 单元与目标映射

下面的命令分别提取两个分区的单元。目标库清单按[语料清单](#语料清单)一节的 LibriTTS 单独扫描命令或三分区命令生成。已有冻结映射时只执行 `units`，保留原来的 `targets.jsonl`。重新生成映射时，`--mode speaker` 表示每条源录音先从目标说话人中等概率抽取一人，再从该说话人的录音中抽取一条。

```bash
for part in libri_test train-clean-360; do
  units "data/$part/source.jsonl" "data/$part/units"
  python -m n019.targets --source-manifest "data/$part/source.jsonl" \
    --target-manifest data/manifests/libritts_train_other_500.jsonl \
    --mode speaker --seed 20261102 --out "data/$part/targets.jsonl"
done
```

`source.jsonl`、`units/unit_records.jsonl` 和 `targets.jsonl` 按语句 ID 对应。`targets.jsonl` 记录 `source_id`、`source_speaker` 与 `target_speaker`。固定随机种子时，清单顺序仍可能影响目标分配。使用已有映射复查结果时，省略循环中的 `python -m n019.targets`，避免覆盖原文件。

### 推理前检查

下面的检查比较三份清单的语句编号，核对源说话人、目标库覆盖范围和单元文件路径。只构建了测试集时，从 `counts` 中去掉 `train-clean-360` 即可。

```bash
python - <<'PY'
import os
import numpy as np
from pathlib import Path
from n019.manifest import iter_jsonl

models = Path(os.environ["N019_DU_ASSETS"])
with np.load(models / "nt_target_bank.npz") as nt, np.load(models / "ecapa_target_bank.npz") as ec:
    targets = set(nt.files)
    assert targets == set(ec.files), "Target bank IDs differ"
counts = {"libri_test": (1934, 40), "train-clean-360": (104014, 921)}
for part, (n, speakers) in counts.items():
    folder = Path("data") / part
    source = {r["id"]: r["speaker"] for r in iter_jsonl(folder / "source.jsonl")}
    assert len(source) == n and len(set(source.values())) == speakers
    seen = set()
    for r in iter_jsonl(folder / "units/unit_records.jsonl"):
        assert r["id"] not in seen and Path(r["codes_path"]).is_file(), r["id"]
        seen.add(r["id"])
    assert seen == set(source), part
    seen.clear()
    for r in iter_jsonl(folder / "targets.jsonl"):
        key = r["source_id"]
        assert key not in seen and source[key] == r["source_speaker"], key
        assert r["target_speaker"] in targets, key
        seen.add(key)
    assert seen == set(source), part
    print(part, len(seen), "utterances,", speakers, "speakers")
PY
```

## 批量匿名化

```bash
bash scripts/batch.sh DU-ecapa-nt run01 libri_test
bash scripts/batch.sh DU-ecapa-nt run01 train-clean-360
```

[batch.sh](scripts/batch.sh) 逐句合成音频，写入 `runs/DU-ecapa-nt/run01/<分区>/`，再调用 [export_vpc_anon.py](src/n019/export_vpc_anon.py) 导出带后缀 `_DU_ecapa_nt_run01` 的 VPC 数据。

| 分区 | `anon.jsonl` 行数 | 用途 |
|---|---:|---|
| `libri_test` | 1,934 | 注册、试验语音与质量评测 |
| `train-clean-360` | 104,014 | S 攻击器训练 |

波形生成中断后可用同一命令续跑。程序会核对 `recipe.json` 的输入指纹。修改权重、清单或目标映射后应使用新批次名。小规模任意文件集合可直接运行 `python -m n019.anonymize --help` 查看参数，`batch.sh` 只接受两个正式分区的完整数据。

## 九项评测

VoicePrivacy 评测代码使用 v2 版本。以下命令在新的 `vendor/` 工作目录中检出本项目使用的版本。已准备好的仓库无需重复克隆。

```bash
mkdir -p vendor
git clone --branch v2 https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024.git vendor/Voice-Privacy-Challenge-2024
git clone https://github.com/leto19/WhiSQA.git vendor/WhiSQA
git -C vendor/WhiSQA checkout 0ad007e97093aa54c0c8cdac1af3e6ad6305af3f
```

UTMOS 的推理代码来自 [UTMOS-demo](https://huggingface.co/spaces/sarulab-speech/UTMOS-demo)。`score.py` 依赖同目录的 `model.py` 和 `lightning_module.py`。评分时还需要 `wav2vec_small.pt`，它和 `model.ckpt` 放在同一目录。

```bash
mkdir -p vendor/UTMOS22-demo models/mos/UTMOS22-mirror
base=https://huggingface.co/spaces/sarulab-speech/UTMOS-demo/resolve/main
for file in score.py model.py lightning_module.py LICENSE; do
  curl -fL "$base/$file" -o "vendor/UTMOS22-demo/$file" || exit 1
done
(cd vendor/UTMOS22-demo && sha256sum -c ../../scripts/utmos.sha256)
curl -fL "$base/wav2vec_small.pt" -o models/mos/UTMOS22-mirror/wav2vec_small.pt
curl -fL "$base/epoch%3D3-step%3D7459.ckpt" -o models/mos/UTMOS22-mirror/model.ckpt
bash scripts/install_fairseq.sh
```

[Fairseq 安装脚本](scripts/install_fairseq.sh)在当前虚拟环境安装 0.12.2，校验源码包后修正 Python 3.11 的数据类默认值，并适配本项目的 Hydra 与 OmegaConf 版本。已有源码包时可传入 `fairseq-0.12.2.tar.gz` 的路径。VPC v2 默认检查旧版依赖，[兼容入口](src/n019/vpc_eval_compat.py)改用本项目的 [requirements-train.txt](requirements-train.txt) 检查版本。

将 [VPC 官方模型](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases) 中的 `asr/` 和 `asv_orig/` 放入 `models/vpc/exp/`。下列命令保留原 ASR 权重，在 `asr_n019_local/` 中生成指向本地配置的 `hyperparams.yaml`，并链接 `asr.ckpt`、`tokenizer.ckpt` 和 `wav2vec2.ckpt`。

```bash
mkdir -p models/wav2vec2-config
for file in config.json preprocessor_config.json; do
  curl -fL "https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self/resolve/54074b1c16f4de6a5ad59affb4caa8f2ea03a119/$file" -o "models/wav2vec2-config/$file" || exit 1
done
bash scripts/prepare_asr.sh models/wav2vec2-config
```

其余权重和代码按下表放置。E-VPC 脚本需要在 VPC 工作副本中创建 `data` 符号链接，若已有同名真实目录则停止。原始数据应放在上一节的 `data/vpc/data/`。

| 路径 | 内容 |
|---|---|
| `vendor/Voice-Privacy-Challenge-2024` | [VPC 2024](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024)，需有 `run_evaluation.py` |
| `vendor/UTMOS22-demo` 和 `vendor/WhiSQA` | [UTMOS-demo](https://huggingface.co/spaces/sarulab-speech/UTMOS-demo) 与 [WhiSQA](https://github.com/leto19/WhiSQA/tree/0ad007e97093aa54c0c8cdac1af3e6ad6305af3f) |
| `models/mos/` 和 `models/whisper-small/` | `UTMOS22-mirror/` 下的两个权重、[WhiSQA](https://github.com/leto19/WhiSQA) 的 `WhiSQA_single_head.pt`、[Whisper small](https://huggingface.co/openai/whisper-small) 的本地模型目录 |
| `models/vpc/exp/` | `asv_orig/`、`asr_n019_local/`，均需模型和 `hyperparams.yaml` |
| `models/wpro/` | W-NT 基础模型的 `config.json`、`model.safetensors`、`spk_embeddings.py` |

```bash
bash scripts/evaluate.sh DU-ecapa-nt run01
cat runs/DU-ecapa-nt/run01/nine.json
cat runs/DU-ecapa-nt/run01/comparison.md
```

[evaluate.sh](scripts/evaluate.sh) 先运行 WER、UTMOS、WhiSQA，再执行两套说话人验证评测。WER 使用 1,496 条试验语音，音质评测使用 1,934 条录音。

- [evpc_il.sh](scripts/evpc_il.sh) 使用原始攻击器。[evpc_s.sh](scripts/evpc_s.sh) 在匿名训练集上训练 ECAPA 攻击器。
- [train_wnt_s.sh](scripts/train_wnt_s.sh) 冻结 WavLM 并训练 W-NT S 攻击器。[wnt.sh](scripts/wnt.sh) 运行 I、L、S 三种条件。两种 S 训练均为 10 轮。
- [assemble_paper_metrics.py](src/n019/assemble_paper_metrics.py) 汇总九项结果。完整的 `nine.json` 中，`missing` 为空，`values` 包含九个有限数值。[compare_paper.py](src/n019/compare_paper.py) 再读取[论文表 1](configs/paper_table1.json)，生成 `comparison.json` 和 `comparison.md`。

正式测试的参考文本与试验标签只用于评分。模型和参数在开发集上确定。不同攻击器训练轮数、目标映射及模型版本的结果应分别记录。

## 多句联合筛选

同一说话人的录音按发布顺序放在一次命令中。每句生成六条候选，输出一条。下一句的评分只使用此前的原声和已发布的结果。不同说话人分开运行，避免混用历史。

先在仓库根目录解压[配套模型](../../README.md#模型下载)，按本页环境安装训练依赖，并将 W-PRO 与 VPC 原声 ASV 分别放在 `models/wpro/` 和 `models/vpc/exp/asv_orig/`。以下命令在 `algorithms/n019/` 下执行。输入是文件名不同的 16 kHz 单声道 WAV 或 FLAC，输出目录须为新目录。

```bash
python -m n019.joint_release --voice nt --device cpu \
  --input data/speaker01/01.wav data/speaker01/02.wav \
  --out runs/joint-nt
```

`--voice ecapa` 切换声码器和目标向量库。两种声码器都使用无条件时长预测器，评分均需要两套声纹模型。只检查六条候选的合成时可加 `--render-only`，这一步不加载声纹模型，也不输出筛选结论。使用 CUDA 时指定 `--device cuda`。

[候选生成](src/n019/joint_release.py)按录音名抽取六个不同的目标。前两条使用预测时长，后四条叠加平滑的局部语速变化，最后两条在提取离散单元前还会重采样。复用已有目标时，传入 `--targets runs/joint-nt/targets.json`，其中每个键为不含扩展名的录音名，值为按候选顺序排列的六个说话人编号字符串。

[联合筛选器](src/n019/joint_selector.py)对原声与候选分别提取的两组向量计算三组代价。A 衡量当前句的相似度偏差，B 加入候选扰动惩罚，C 还考虑历史聚合后的相似度与分散程度。先选 C 最小项。只有 B 最小项的 C 代价不超过首选值加 0.10，且 A 代价严格更低时才换选。中心与尺度来自 516 条开发集录音，参数保存在 [joint.json](configs/joint.json)。筛选不读取转写文本、试验标签或测试分数。

`0000-selected.wav` 是第一句的发布结果。`choices.jsonl` 逐句保存三组代价、首选项、备选项和最终下标，编号从 0 开始。目录内其余候选供复查。网页的单句接口没有跨请求历史，条件时长场景的 1、2、4 个候选仅用于句长筛选。

### 多句实验划分

多句实验使用 [LibriSpeech train-clean-360](https://www.openslr.org/12/) 的原始录音。只做这项实验时，解压 LS360 即可，不用生成整套 S 训练语音。固定划分保存在 [joint_split.csv](configs/joint_split.csv)，只含编号和顺序。`group` 为四组各 48 人，合计 192 人，男女各 96 人。`phase` 区分同一人的两个章节，`slot` 为章内位置，负数表示注册录音。

| 章节 | 每人注册 | 每人试验 | 用途 |
|---|---:|---:|---|
| A | 2 | 4 | 保留的另一章节，独立于 B 的发布序列 |
| B | 3 | 10 | 按 `slot` 从 0 到 9 连续发布，注册语音单独留存 |

清单共 3,648 条。B 章的 1,920 条发布录音用于多句复测。下面按清单顺序列出首位说话人的十个文件，保留原文件名以便重现目标抽样。每换一位说话人都要新启一次 `joint_release`，清空历史。

```bash
mkdir -p data/joint
python - <<'PY'
import csv
from pathlib import Path

root = Path("data/corpora/LibriSpeech/train-clean-360")
with open("configs/joint_split.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
speaker = rows[0]["speaker"]
batch = {int(r["slot"]): r["utterance_id"] for r in rows
         if r["speaker"] == speaker and r["phase"] == "B" and int(r["slot"]) >= 0}
files = []
for slot in range(10):
    key = batch[slot]
    sp, chapter, _ = key.split("-")
    path = root / sp / chapter / (key + ".flac")
    if not path.is_file():
        raise FileNotFoundError(path)
    files.append(str(path))
Path("data/joint/first.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
PY
mapfile -t inputs < data/joint/first.txt
python -m n019.joint_release --voice nt --device cuda \
  --input "${inputs[@]}" --out runs/joint-first-nt
```

这条命令输出十句匿名语音和选择记录。`evaluate.sh` 统计的是标准 `libri_test` 九项指标，不会生成多句实验的 WeSpeaker 对照表。

## 句长筛选实验

输入包括 `libri_test` 的单元清单、目标映射、三个时长模型以及两套目标向量。实验不需要合成波形或训练攻击器。

```bash
source scripts/env.sh
python scripts/duration_check.py
python scripts/duration_summary.py
```

第一条 Python 命令将预测帧数缓存到 `runs/duration_check/qa/duration.npz`，第二条统计候选数为 1、2、4 时的句长偏差。批量实验按固定随机种子抽样，在线服务按文件摘要和种子抽样，因此候选人不一定相同。句长统计与上节的说话人验证评测相互独立。

## 测试

在训练环境中使用配套模型执行以下命令。最后一条命令在本地检查课程方法配置中的两组样例、跨域响应和下载文件。自训模型的文件指纹和波形通常与公开样例不同。

```bash
source scripts/env.sh
export N019_ASSETS="$PWD/../../models/base" N019_DU_ASSETS="$PWD/../../models/du"
export N019_HUBERT_MODEL="$N019_ASSETS/hubert"
export N019_CODEBOOK="$N019_ASSETS/kmeans_k200.npz"
export N019_TARGET_BANK="$N019_DU_ASSETS/nt_target_bank.npz"
export N019_VOCODER="$N019_DU_ASSETS/nt_vocoder.pt"
unset N019_MODEL_MANIFEST
export N019_DEVICE=cpu
python -m pytest -q tests service/tests
python check_offline.py
```

[test_batch.py](tests/test_batch.py) 比对八个场景的批量合成波形。[test_studio.py](service/tests/test_studio.py) 检查 32 条样例的接口结果、选择记录和音频。未提供模型时，执行 `unset N019_DU_ASSETS` 后只运行 pytest，跳过依赖配套模型的测试和离线接口检查。
