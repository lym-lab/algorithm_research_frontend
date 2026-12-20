# 使用说明

本文说明如何运行 Framelet-SVD 音频水印实验、固定 alpha 的 DWT-SVD 对照基线，以及如何在 Python 中调用嵌入/提取和鲁棒性评估接口。

## 环境准备

建议使用 Python 3.10 或更新版本，并在项目根目录创建虚拟环境：

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas pytest
```

可选依赖：

- MP3 攻击需要本机可执行的 FFmpeg。使用 `--skip-mp3` 可在没有 FFmpeg 时跳过该攻击。
- G.711 语音攻击需要 FFmpeg。`--include-g711` 会分别评估 A-law 和 mu-law；论文未说明采用的 G.711 压扩律，因此两个变体均单独标注。
- 真实语音 PESQ 需要 `python -m pip install pesq`，支持 8 kHz 窄带和 16 kHz 宽带信号。
- 真实音乐 ODG 需要符合 ITU-R BS.1387 的 PEAQ 实现。将其封装成 Python evaluator 后，通过 `--odg-evaluator package.module:function` 接入。

默认 `mock` evaluator 仅用于测试流程，不是有效的 ODG 或 PESQ 测量结果。

## 数据准备

主实验当前接受单个 WAV 文件路径，不会自动下载或扫描数据集目录。数据集请按许可自行获取并放入 `data/raw/`。立体声 WAV 会转为单声道；整数 PCM 会归一化为浮点信号。建议在实验记录中保存数据来源、采样率和文件校验值。

`--payload` 表示一条循环水印的比特数，不是 bps。当前嵌入实现每帧写入 12 位，所选帧的总容量须足以嵌入至少一份水印；末尾可以包含不完整重复。自适应搜索将不完整重复中实际嵌入的 1 位一并计入式(30)的误差能量。可用固定 seed 重现随机水印：`--seed 2026`。

## 主实验

命令行参数：

| 参数 | 说明 |
| --- | --- |
| `--dataset` | WAV 文件路径，必填。 |
| `--frame-size` | 非重叠帧长，可选 `128`、`256`、`512` 或 `1024`。 |
| `--payload` | 循环水印比特数，必填。 |
| `--signal-type` | `music` 或 `speech`。 |
| `--alpha-mode` | `fixed` 使用固定 alpha；`adaptive` 执行两级搜索。 |
| `--alpha` | 固定模式的 alpha，默认 `0.05`。 |
| `--alpha-delta` | 自适应第二级搜索步长，默认 `0.03`。 |
| `--extraction-mode` | `fixed`（默认）先对重复观测取均值；`paper` 使用逐帧非对角均值门限和多数表决。 |
| `--epsilon` | 仅 `fixed` 模式必填；`paper` 模式必须省略，由每帧观测计算门限。 |
| `--quality-evaluator` | `mock`、`pesq` 或 `odg-plugin`。默认 `mock`。 |
| `--odg-evaluator` | ODG evaluator 的导入路径，如 `my_peaq_adapter:evaluate`。 |
| `--seed` | 随机水印和优化阶段攻击的种子，默认 `2026`。 |
| `--attack-seed` | 最终攻击评估的随机种子；省略时使用 `--seed`，不改变水印或优化阶段的种子。 |
| `--save-watermarked` | 保存水印后的 32 位浮点 WAV；语音同时保存浊音帧选择信息。 |
| `--results-dir` | 输出根目录，默认 `results/`。 |
| `--skip-mp3` | 跳过 FFmpeg MP3 攻击。 |
| `--include-g711` | 对语音额外评估 G.711 A-law 和 mu-law；仅适用于 `speech`，需要 FFmpeg。 |

固定 alpha 音乐实验：

```powershell
python experiments/run_experiment.py `
  --dataset data/raw/music.wav `
  --frame-size 256 `
  --payload 12 `
  --signal-type music `
  --alpha-mode fixed `
  --alpha 0.05 `
  --extraction-mode paper `
  --skip-mp3
```

使用 mock evaluator 演示自适应搜索。该结果只验证程序流程，不可作为论文 ODG 结果：

```powershell
python experiments/run_experiment.py `
  --dataset data/raw/music.wav `
  --frame-size 256 `
  --payload 12 `
  --signal-type music `
  --alpha-mode adaptive `
  --extraction-mode paper `
  --quality-evaluator mock `
  --skip-mp3
```

真实 ODG 模式需提供 evaluator。函数应接受 `(reference, candidate, sample_rate)` 并返回一个 ODG 浮点分数：

```powershell
python experiments/run_experiment.py `
  --dataset data/raw/music.wav `
  --frame-size 256 `
  --payload 12 `
  --signal-type music `
  --alpha-mode adaptive `
  --extraction-mode paper `
  --quality-evaluator odg-plugin `
  --odg-evaluator my_peaq_adapter:evaluate
```

真实 PESQ 语音模式示例：

```powershell
python experiments/run_experiment.py `
  --dataset data/raw/speech_16khz.wav `
  --frame-size 256 `
  --payload 12 `
  --signal-type speech `
  --alpha-mode adaptive `
  --extraction-mode paper `
  --quality-evaluator pesq `
  --skip-mp3
```

PESQ evaluator 会依据采样率选择 NB/WB；其他采样率不受 PESQ 包支持。语音会按 ZCC/STE 分类，只对浊音帧嵌入；浊音筛选依赖帧长，脚本对不在 10–20 ms 范围内的帧长给出警告。

上述命令使用论文逐帧门限与多数表决。同一模式用于第二级 alpha 优化和最终评估；末次水印循环不完整时，每位使用其实际观测次数，平票判 1。语音提取仍使用嵌入端保存的浊音帧选择以保持对齐。

NOIZEUS 8 kHz 语音的 16 ms 帧使用 `--frame-size 128`，`--payload 120` 对应 10×12 水印的位数，浊音帧中的名义嵌入率为 750 bps。CLI 生成的是随机二值水印，不是论文图4的图像。自适应搜索以完整语音计算 PESQ 和攻击 BER；日志记录每个搜索观测与候选结果。语音优化只从实测 PESQ 为 3.5–4.5 的候选中选择；若没有合格候选，需减小 `--alpha-delta` 后重试。可用不同的 `--attack-seed` 测试新的噪声和裁剪随机实例；其他确定性攻击并未改变，也不能视为全新的独立攻击条件。

补测论文表 8 中未纳入默认攻击集的 G.711 时，可在语音命令中添加 `--include-g711`。评估表会分别列出 `g711_alaw` 和 `g711_mulaw`，不要将其中任一结果直接当作论文未注明压扩律的 G.711 结果。

`python scripts\reoptimize_music_cached_quality.py` 校验音乐输入和实现后，对已测 ODG 合格候选重新计算论文规则 BER 并选取 alpha；它复用已记录的近似 ODG，**不重新运行 PEAQ**，也只适用于脚本指定的候选及来源记录。

## 输出文件

每次主实验生成唯一时间戳文件：

- `results/tables/<音频名>_<类型>_<时间戳>.csv`：逐攻击 BER、攻击标签和实验参数。
- `results/logs/<音频名>_<类型>_<时间戳>.log`：运行参数、SNR、质量分数和 BER 汇总。
- `results/logs/<音频名>_<类型>_<时间戳>_metadata.npz`：非盲提取需要的每帧 `U1/V1` 和比特映射。保留此文件才能从对应水印音频提取。
- 使用 `--save-watermarked` 时：`results/audio/<音频名>_<类型>_<时间戳>_watermarked.wav`，为未经归一化的 32 位浮点 WAV，供试听；峰值超过 1 时日志会警告播放可能削波。
- 语音保存 WAV 时另有 `results/logs/<音频名>_<类型>_<时间戳>_voiced_frames.npz`；非盲提取需要此浊音帧选择信息、上述元数据及对应的帧长和音频长度。

输出根目录可用 `--results-dir` 修改。

## DWT-SVD 基线

当前基线固定 `alpha=0.05`，用 Haar DWT 近似子带并支持三种帧长。示例：

```powershell
python experiments/baseline_dwt_svd.py `
  --dataset data/raw/music.wav `
  --frame-size 256 `
  --payload 12 `
  --epsilon 0.025
```

结果写入 `results/baseline_dwt_svd/`，包括水印 WAV、非盲提取 NPZ 元数据和 BER/SNR 摘要 CSV。该脚本是当前项目的 DWT-SVD 对照变体；Al-Haj 原文的精确子带和块布局尚未核实，不能当作逐式复现结果。

## Python API

低层嵌入和提取共享同一个 NPZ 元数据文件：

```python
from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import bit_error_rate

watermarked = embed_audio(
    audio,
    watermark_bits,
    alpha=0.05,
    metadata_path="results/logs/embed_metadata.npz",
    frame_length=256,
)
recovered_bits = extract_watermark(
    watermarked,
    metadata_path="results/logs/embed_metadata.npz",
    extraction_mode="paper",
)
ber = bit_error_rate(watermark_bits, recovered_bits)
```

评估多种攻击时，`evaluate_robustness` 需要 `metadata_path`，因为当前提取方式是非盲提取：

```python
from src.framelet_svd_audio_wm.attacks import paper_attack_set
from src.framelet_svd_audio_wm.metrics import evaluate_robustness

attacks = paper_attack_set(sample_rate=48000, signal_type="music", include_mp3=False)
ber_table = evaluate_robustness(
    watermarked,
    watermark_bits,
    attacks,
    metadata_path="results/logs/embed_metadata.npz",
    epsilon=0.025,
)
print(ber_table)
```

该鲁棒性示例使用默认固定门限；如需论文规则，可用 `functools.partial(extract_watermark, extraction_mode="paper")` 作为 `extractor`，并传入 `epsilon=None`。

## 测试

在项目根目录运行：

```powershell
python -m pytest -q
```

测试使用合成信号，不代表真实数据库上的 ODG、PESQ 或攻击 BER 结果。
