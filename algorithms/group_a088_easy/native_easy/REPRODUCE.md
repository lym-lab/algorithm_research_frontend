# EASY 音频实验复现

本项目依据 EASY 论文实现训练、逐语句匿名化、VoicePrivacy 2024 WAV 导出和结果对照。表 1 的参考值来自论文。[论文正式版](https://www.isca-archive.org/interspeech_2025/yao25_interspeech.pdf)

```mermaid
flowchart LR
    A[训练音频] --> S[说话人编码与分类]
    A --> E[波形编码]
    S --> R[减去说话人向量]
    E --> R
    R --> V1[第 1 层 VQ]
    V1 --> V2[第 2 至 8 层残差 VQ]
    W[WavLM 第 6 层与 K-means] -. 语义监督 .-> V1
    M[emotion2vec 帧特征] -. 情感监督 .-> V2
    V1 --> D[拼接身份向量并解码]
    V2 --> D
    S -. 训练时的身份向量 .-> D
    P[推理时的伪说话人向量] --> D
    D --> Q[VoicePrivacy 2024 评测]
```

## 课堂验收

用 Windows 上已配置的本地环境，在 `A088-EASY` 目录运行。命令每次写入新的结果目录，方便重复演示。

```powershell
$run = "runs/demo-cpu-$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe -m easy_repro smoke --device cpu --paper-model --teachers --gan --output $run
```

演示读取两段真实语音，用 WavLM 第 6 层和 K-means 生成语义标签，用 emotion2vec 提取情绪特征，再以批大小 1 跑两次训练更新，其中第二步从检查点续跑。随后代码构建说话人向量池，生成 16 kHz 匿名 WAV，并导出 VoicePrivacy 的 `wav.scp`。2026-12-03 在本地 CPU 上实测通过，耗时 77.3 秒。两步训练的音频用于检查链路，匿名质量通过正式的 EER、WER 和 UAR 实验衡量。

- [演示运行记录](runs/demo-cpu-20261203-132845/benchmark.json) · [两步训练损失](runs/demo-cpu-20261203-132845/training/losses.jsonl)
- [输入 WAV](runs/demo-cpu-20261203-132845/input-0.wav) · [输出 WAV](runs/demo-cpu-20261203-132845/anonymized/sample-0.wav) · [评测格式索引](runs/demo-cpu-20261203-132845/data/libri_dev_trials_f_easy/wav.scp)

讲解时可以按流程图说明，训练先从语音表示中分离说话人向量，再用首层 VQ 保留语义、后七层保留情绪相关信息。匿名化时，解码器拼接伪说话人向量以改变身份，仍使用语音的量化表示来重建波形。

- **表 1 衡量匿名化后的三项表现。** 测试集上，EASY 相比公开基线 B1 的 EER 从 6.07% 升到 45.10%，说话人更难被认出。WER 从 2.91% 降到 2.69%，字词识别错误略少。UAR 从 42.78% 升到 63.43%，情绪分类的平均类别召回率更高。[EASY 与 B1 公开结果图](runs/check-b1/table1.png)
- **表 2 检查不同蒸馏损失的作用。** 去掉说话人蒸馏，EER 从 45.89% 降到 31.84%。去掉语义蒸馏，WER 从 2.70% 升到 6.21%。去掉情绪蒸馏，UAR 从 63.81% 降到 60.05%。[论文表 2](https://www.isca-archive.org/interspeech_2025/yao25_interspeech.pdf#page=4)
- **表 3 用重建音频检查各量化层。** 只用第 1 层比只用第 2 至 8 层的 WER 低（13.48% 对 26.54%），只用第 2 至 8 层的 UAR 则更高（41.28% 对 32.79%）。两组结果支持语义和情绪信息在不同层的相对分工。[论文表 3](https://www.isca-archive.org/interspeech_2025/yao25_interspeech.pdf#page=4)

验收时用本地运行记录展示代码链路，用论文和公开基线的结果解释指标。

## 1. 环境与本地检查

下面的命令均从 `A088-EASY` 运行。建议使用 CPython 3.11 或 3.12 的独立环境。Windows 上若 `python` 指向 MSYS2 的 Python，应使用能安装 PyTorch Windows wheel 的 CPython。四卡训练使用 Linux、CUDA 和 NCCL，官方评测按挑战赛仓库说明在单独的环境安装。[官方评测仓库](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024)

```bash
python -m pip install -r requirements-repro.txt
python -m easy_repro smoke --output runs/smoke
python -m easy_repro smoke --teachers --gan --output runs/smoke-teachers-gan
```

`smoke` 用两个上游语音样例验证训练、检查点续训、说话人池、WAV 输出和单个挑战赛子集的导出。默认使用随机教师目标。`--teachers` 加载本地 WavLM 和 emotion2vec，`--gan` 加入 HiFi-GAN 判别器更新。这些检查使用两步训练，生成音频仅用于检查文件与数据流。

本地 Windows CPU 已通过 `smoke --teachers --gan`，输出包括 [两步训练日志](runs/smoke-teachers-gan/training/losses.jsonl)、[匿名音频样例](runs/smoke-teachers-gan/anonymized/sample-0.wav) 和 [VoicePrivacy 格式索引](runs/smoke-teachers-gan/data/libri_dev_trials_f_easy/wav.scp)。用公开的 VPC B1 成绩核对了表 1 的结果解析与 [绘图输出](runs/check-b1/table1.png)。正式训练和评测仍需完整训练语料、挑战赛数据、评测模型及训练算力。

### 单卡 CUDA 测试

在带 RTX 2080 的机器上使用 CUDA 版 PyTorch 和 Torchaudio。可在独立环境先安装官方 CUDA 12.6 版，再安装其余依赖。[PyTorch 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-repro.txt
python -m easy_repro smoke --device cuda:0 --paper-model --teachers --gan --output runs/2080-smoke
```

`--paper-model` 使用 `configs/paper.json` 中的模型结构和 10,240 样点训练片段，将批大小设为 1，跑两步训练。成功后 `benchmark.json` 会记录显卡型号、整体耗时及 PyTorch 分配和预留的峰值显存。测试覆盖训练和推理链路，论文指标需要用正式语料评测。

## 2. 生成训练数据索引和教师标签

在 Linux 的数据盘上，可以用下列命令预先下载公开材料。`train` 会按 OpenSLR 校验值检查六个训练归档并解压，`vpc` 会检查并保留四个公开评测 ZIP。两条命令都可以在下载中断后重新执行。将 `/mnt/easy-data` 换成已挂载的数据盘路径。VoicePrivacy 打包语音和 IEMOCAP 仍需分别从主办方和 USC 获取。 [VoicePrivacy 注册](https://forms.office.com/r/T2ZHD1p3UD) · [IEMOCAP 申请](https://sail.usc.edu/iemocap/iemocap_release.htm)

```bash
bash scripts/prepare_public_data.sh train /mnt/easy-data
bash scripts/prepare_public_data.sh vpc /mnt/easy-data
```

脚本解压后的语料根目录为 `/mnt/easy-data/corpora/LibriSpeech` 和 `/mnt/easy-data/corpora/LibriTTS`，评测 ZIP 位于 `/mnt/easy-data/vpc2024-public`。

将两套语料解压至有足够空间的磁盘。语料根目录应直接包含 `train-clean-100` 等子目录。开发集和测试集留给评测。[LibriSpeech](https://www.openslr.org/12/) · [LibriTTS](https://www.openslr.org/60/)

```bash
python -m easy_repro manifest --librispeech /corpora/LibriSpeech --libritts /corpora/LibriTTS --output runs/easy/train.jsonl
python -m easy_repro fit-kmeans --manifest runs/easy/train.jsonl --output runs/easy/centers.npy --device cuda
python -m easy_repro cache-features --manifest runs/easy/train.jsonl --centers runs/easy/centers.npy --output /scratch/easy-features --device cuda
```

小规模真实语料试跑可在 `manifest` 加 `--split train-clean-100`，或提供自选的 UTF-8 JSONL。每行需要 `id`、`speaker`、`audio`，相对音频路径以 JSONL 所在目录为准。训练时语料须至少覆盖两个说话人，并有足够的条目组成一个 batch。离线缓存按音频帧存储半精度情感特征，完整语料需要额外的磁盘空间。

## 3. 训练与匿名化

```bash
torchrun --standalone --nproc-per-node=4 -m easy_repro train --device cuda --manifest runs/easy/train.jsonl --features /scratch/easy-features --config configs/paper.json --output runs/easy/model --workers 4
python -m easy_repro build-pool --manifest runs/easy/train.jsonl --checkpoint runs/easy/model/generator.pt --output runs/easy/pool.pt --device cuda
python -m easy_repro render --manifest runs/easy/demo.jsonl --checkpoint runs/easy/model/generator.pt --pool runs/easy/pool.pt --output runs/easy/audio --device cuda
```

单卡正式运行可以保留 `configs/paper.json` 的全局批大小 64 和 50,000 次更新。`--accumulation-steps 4` 将每批按四卡 DDP 的分组顺序切成四个 16 样本的微批，判别器与生成器每个全局批各更新一次。单卡要重新前向计算生成的样本，整轮费用和耗时取决于实测吞吐。

```bash
python -m easy_repro train --device cuda:0 --accumulation-steps 4 --manifest runs/easy/train.jsonl --features /scratch/easy-features --config configs/paper.json --output runs/easy/model --workers 4
```

用 `--resume runs/easy/model/latest.pt` 从检查点继续训练。保留相同的数据、模型、特征缓存和四组批次划分时，四卡 DDP 检查点可由单卡累积模式接续，各设备的浮点结果可能有差异。`generator.pt` 只含推理所需状态。`losses.jsonl` 记录训练损失，`render` 的 `--identity original` 可试听重建，默认 `--identity anon` 会以逐语句随机种子生成替代说话人向量。说话人池从训练语料构建。

### 分段推理与说话人向量采样

`render` 和 `vpc-export` 的 `--chunk-samples 10240` 采用与训练相同的 0.64 秒窗口。每个重叠窗口分别估计源说话人向量，保留窗口中心以拼接音频。匿名化时，同一条语音的所有窗口共用一次采样产生的替代向量。

`--gaussian-from-pool` 用候选说话人向量的均值和逐维标准差采样。另一种可选模式 `--gaussian-pool-covariance` 使用候选向量的经验协方差来保留维度间的相关性。两个选项互斥，均排除已知源说话人。新模式属于本项目的推理实验，旧命令行为不变。

在 5.93% 权重上复测 H200 时使用整句推理，传入 `--gaussian-pool-covariance --gaussian-std 2 --alpha 0.5 --pool-size 10 --rvq-beam-width 3 --seed 2025`。H 和 H175 只将 `--gaussian-std` 分别改为 1.5 和 1.75。每种设置都使用新的输出目录。对 `vpc-export` 追加 `--sampling-key utterance` 并使用独立后缀。标记中的 5.93% 仅为旧系统的测试集成绩，新系统需重新评测。

复测 HMS 时，在 H 的参数上追加 `--residual-calibration ../night_easy/hms-593.npz`，并保留 1.5 的采样尺度。这个参数在第 2 至 8 层残差特征上同时应用均值和标准差校正，两项强度固定为 0.5。校正只支持整句全层推理，加载时会检查生成器哈希和量化搜索宽度。详见[第二轮开发集实验](../night_easy/ROUND2.md)。

`--rvq-beam-width 3` 保留第一层语义码，在其余层搜索残差码字。每帧仅在新组合降低量化误差时采用它。该选项在 `render` 和 `vpc-export` 中可用，评测导出会记录搜索宽度。

复测 6.56% WER 基线时使用整句推理、`--gaussian-from-pool --rvq-beam-width 3 --seed 2025` 和该检查点对应的向量池。给 `vpc-export` 加 `--sampling-key utterance`，即可和 `render` 一样只用语句 ID 派生随机种子。历史导出默认使用“数据集名/语句 ID”，两种规则应使用不同的输出后缀。

### 缩规模训练

预算有限时，用两套语料的训练分区按比例抽取 50,000 条。保持复现模型、损失和有效批量 64，先做 5,000 次更新。下面复用训练语料生成的 WavLM 聚类中心。若中心文件尚未生成，可先用第 2 节的命令在训练清单上拟合。评测用的开发集和测试集独立保留。

```bash
run=/mnt/easy-data/runs/easy-50k
python -m easy_repro manifest --librispeech /mnt/easy-data/corpora/LibriSpeech --libritts /mnt/easy-data/corpora/LibriTTS --limit 50000 --seed 2025 --output "$run/train.jsonl"
python -m easy_repro cache-features --manifest "$run/train.jsonl" --centers runs/easy/centers.npy --output "$run/features" --device cuda:0
python -m easy_repro train --device cuda:0 --accumulation-steps 4 --manifest "$run/train.jsonl" --features "$run/features" --config configs/paper.json --steps 5000 --output "$run/model"
```

若开发集试听或指标表明还需要训练，先把 `"$run/model/generator.pt"` 复制为 `"$run/model/generator-5000.pt"` 供对比。随后在相同训练命令上改用 `--steps 10000` 并加 `--resume "$run/model/latest.pt"`，从第 5,000 步继续。汇报时记录实际样本数、说话人数、更新数，以及开发集或正式评测使用的指标。

本地 CPU 用 12 条缓存了教师特征的真实语音、批大小 8 实测跑完 8 次更新，首步后平均 33.46 秒/步。该记录用来估算训练耗时。[CPU 训练测速日志](runs/cpu-train-timing-20261203-133809/timed.log)

### 本地微调解码器

可用现有生成器和训练清单单独微调解码器，以降低重建失真。微调缓存原模型的量化表示，冻结编码器、说话人网络和量化器，使用 Mel 重建损失与多分辨率频谱损失。每个输出是可供 `render` 使用的独立检查点，匿名化前用对应检查点重新构建说话人池。

```bash
python -m easy_repro.adaptation --checkpoint runs/easy/model/generator.pt --manifest runs/easy/train-subset.jsonl --output runs/easy/decoder-adaptation --steps 240 --save-every 120
```

`--utterance-context` 在取训练片段前对整句编码。`--speaker-reference-mix` 可把同一说话人其他录音的向量混入重建条件。选择微调版本时，用独立语音做配对评测，按同一说话人池、采样参数和转写器比较词错误率。

## 4. 复测表 1

准备挑战赛发布页的 `data.zip`、`asv_orig.zip`、`asr.zip`、`ser.zip`，以及授权获取的评测数据。`01_download_data_model.sh` 说明了 LibriSpeech 挑战赛打包集和 IEMOCAP 的来源及目录布局。`vpc-export` 读取原目录的 `wav.scp`、`utt2spk`，写出 16 kHz 单声道 PCM WAV 和评测元数据。对于 `wav.scp` 的管道条目，先将音频物化为原分组 `wav/<utt-id>.wav`。原始和匿名化 WAV 的绝对路径应避免空格，因为挑战赛 SER 代码按空白分割字段。[官方代码和数据说明](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024) · [公开归档](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases) · [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm)

IEMOCAP 可使用 USC 提供的 Without Videos 归档。先解压 VoicePrivacy 的 `data.zip`，再运行 `python scripts/prepare_iemocap.py /path/to/IEMOCAP_full_release_withoutVideos.tar.gz`。脚本校验归档，并且只提取开发集和测试集索引引用的 WAV，不展开整个压缩包。

```bash
python -m easy_repro vpc-export --checkpoint runs/easy/model/generator.pt --pool runs/easy/pool.pt --device cuda --suffix _easy
python -m easy_repro vpc-evaluate --python /path/to/vpc-env/bin/python --suffix _easy
python -m easy_repro table1 --pre sources/Voice-Privacy-Challenge-2024/exp/results_summary/eval_orig_easy/results_orig.txt --post sources/Voice-Privacy-Challenge-2024/exp/results_summary/eval_anon_easy/results_anon.txt --output runs/easy/table1.csv --figure runs/easy/table1.png
```

评测沿用官方 `eval_pre.yaml` 和 `eval_post.yaml`。EER 取重训的 ASV 在匿名注册与匿名试验语音上的男女平均，WER 和 UAR 取官方匿名集成绩。`vpc-export --dataset` 可以先验证一个分组；按论文报告表 1 时使用完整开发集和测试集。对同一配置用相同输出后缀可继续导出，更换模型、说话人池或采样参数时改用新后缀。[评测方案](https://www.voiceprivacychallenge.org/vp2024/docs/VoicePrivacy_2024_Eval_Plan_v2.1.pdf)

## 5. 消融和实现取值

- 表 2 分别复制 `configs/paper.json`，将 `spk`、`lin` 或 `emo` 之一置零。每个变体单独训练、构建说话人池、导出并评测。
- 表 3 使用同一个 EASY 模型。全层、第一层和剩余层重建分别使用 `--identity original --quantizers all|first|residual`，去掉解码端说话人向量使用 `--identity zero --quantizers all`。每个变体使用独立后缀。论文未注明表 3 的 ASV 模型口径，本实现用 `vpc-evaluate --reconstruction` 复用原始 ASV 权重测量重建音频，导出时可以省略 `train-clean-360`。
- 用 `ablations --table table2 --run no-spk <预评测报告> <后评测报告> --output runs/easy/table2.csv` 对照表 2。表 3 使用 `--table table3`，变体名为 `all`、`first`、`residual`、`no-speaker`，同一份重建评测报告传给两个报告参数。可以重复传入 `--run` 汇总多个变体。
- 论文明确报告了 8 层 RVQ、AdamW、衰减率 `0.99`、初始学习率 `2e-4`、重建权重 `45`、全局批大小 `64` 和 `50,000` 步。代码中其余取值包括 16 kHz、320 样点帧步长、1024 个码字、500 个 K-means 中心、WavLM Base 和 0.64 秒训练片段。
- 论文正文将情感蒸馏施加于剩余层，公式用第 `n` 层表示。默认对第 2 至 8 层求平均，`emotion_scope: "last"` 可只使用最后一层。KL 对帧特征施加 softmax 后计算；重建损失采用有效帧的 MAE 和 RMSE；码本通过显式码字损失更新。
- 推理默认混合权重 `0.5`，从池中不放回采样 10 个说话人并排除已知的源说话人，混合标准差为 `1.0` 的高斯向量。这些默认值可通过 `--alpha`、`--pool-size`、`--gaussian-std` 修改。做参数选择时使用开发集，固定后再评测测试集。
