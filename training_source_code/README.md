# XAttnMark 三卡训练与评测代码

本目录包含 XAttnMark 73k 步正式训练、四组消融实验、主线评测、137 项补充评测与独立 EMA 推理包导出的完整源码及离线质量评测依赖。

## 目录结构

```text
training_source_code/
├── run_queue.sh                 # 三卡队列总入口（锁、哈希校验、数据软链、后台调度）
├── SHA256SUMS                   # 全部受控文件的 SHA256 校验清单
├── configs/
│   └── paper_73k.json           # 73k 训练超参数与模型/损失/判别器配置
├── scripts/
│   ├── check_data.py            # 37 GB 训练库与验证库形状/类型/MD5 校验
│   └── prepare_validation.py    # 切分源隔离 777 条验证集 dataset/mixed_paper.npy
├── paper_eval/
│   └── test_5s.npy              # MusicCaps 100×5s 测试音频
├── eval_deps/                   # 离线 Ubuntu 22.04 Python 3.10 质量评测依赖
├── validation_index.json        # 777 条验证集索引与指纹（128/256/64/329）
├── tests/
│   ├── test_queue.py            # 模拟进程验证三卡调度、重试与恢复
│   └── test_integration.py      # 随机权重验证 EMA 导出、独立推理与补测 grid
└── xattnmark/
    ├── __init__.py
    ├── common.py                # 公共常量、哈希、原子读写、封签校验与归档
    ├── schedule.py              # 验证、固定样本观察与梯度探针步数计划
    ├── model.py                 # XAttnMark 模型定义与等相位解码器初始化
    ├── init_utils.py            # 检测器 coherent_fan 初始化与共享参数哈希
    ├── discriminator.py         # 多尺度 STFT 判别器与 hinge 对抗损失
    ├── vendor/                  # AudioCraft SEANet 骨干模块与许可
    ├── codec.py                 # 独立单声道 FFmpeg AAC/MP3 编解码
    ├── augmentations.py         # 16 项训练与评测音频编辑
    ├── losses.py                # TFMaskingLoss / MultiScaleMelSpectrogramLoss / LossBalancer
    ├── probe.py                 # 任务/质量梯度参数空间 VJP 探针
    ├── training.py              # Trainer 训练循环、EMA、在线验证与断点保存恢复
    ├── train.py                 # 五组实验 CLI 入口、配置校验与固定样本诊断
    ├── eval_utils.py            # XAttnMark/AudioSeal 适配器、bit 编码、ROC-AUC、Youden 阈值
    ├── audioseal_baseline.py    # AudioSeal 官方 16-bit 基线包装与权重加载
    ├── evaluate.py              # 主线评测（表 1/5/6/7、图 5/6、质量评测音频）
    ├── quality.py               # 表 4 CPU 质量指标（SI-SNR/PESQ/STOI/ViSQOL/LUFS）
    ├── audit.py                 # 完训审计与对比 CSV 汇总
    ├── plots.py                 # 表 1/4 与图 5/6 SVG 绘制
    ├── svg_panels.py            # 附录多面板 SVG 绘制
    ├── supplement_plan.py       # 137 项补测任务定义与完成检查
    ├── supplement_runner.py     # 单项补测执行器
    ├── speed_search.py          # 附录 C.3.1 变速搜索基准
    ├── examples.py              # 图 11/12 与表 12 耗时/FLOPs/惩罚系数可视化
    ├── supplement.py            # 补测汇总与归档
    ├── summary.py               # 五组完训总汇总与归档
    ├── export.py                # CPU 导出独立可加载 EMA 推理包
    ├── infer.py                 # 独立推理包加载入口（from infer import load）
    ├── preflight.py             # 启动前自检（哈希、编辑、梯度、59k 保存恢复）
    ├── job.py                   # 单分支 train → evaluate → quality → report → export
    ├── controller.py            # 三卡调度器与离线依赖安装
    └── assets/                  # AudioSeal 基线权重、durations.json、py310-headers.zip、许可
```

## 模型与训练口径

- **骨干与初始化**：SEANet 编解码器（`latent_dim=32`），启用解码器等相位初始化（`equal_phase_init=true`）与检测器上采样 `coherent_fan` 初始化；`W_dem` 独立初始化。共享参数哈希保证五组实验骨干、判别器及数据/消息序列对齐。
- **实验组别**：
  - `full`：完整模型（时序调制 `W_M`、交叉注意力消息头、自适应半径 `TFMaskingLoss`）
  - `no_temporal`：将消息注入替换为均值重复（`mean_repeat`）
  - `no_crossattn`：将检测端消息头替换为逐帧线性读出取时间均值，移除查询、解调、注意力与检测端词表
  - `no_gamma`：固定 TF 掩蔽半径为 3（`adaptive_gamma=false`）
  - `no_tf`：移除 TF 掩蔽损失
- **训练超参数**：73,000 步、batch 16、1 s 16 kHz 单声道音频、16 bit 消息；FP32（关闭 TF32/BF16）；Adam `lr=1e-5`、`betas=(0.4, 0.9)`、`weight_decay=0.0`；EMA `0.99`；前 59,000 步采用固定权重（`lambda_tf=1.0`、`lambda_adv=1.0`、`lambda_feat=1.0`、`lambda_l1=0.1`、`lambda_msspec=2.0`、`lambda_detect=10.0`、`lambda_message=10.0`），第 59,000 步起切换为梯度范数平衡（`balancer_ema_decay=0.999`、`balancer_total_norm=1.0`）。
- **验证与增强**：`MSSpec` 按尺度同时加权线性 L1 与 log-MSE 后除以尺度权重和；TF 与 MSSpec 均启用 `cover_mel_edges=true`。验证集按源隔离为 777 条，切分为 `128 / 256 / 64 / 329` 四段（分别用于采样概率更新、训练监控、固定样本诊断与检出阈值标定，阈值仅使用最后 329 条）。AAC/MP3 采用独立单声道 FFmpeg 并发编解码，EnCodec 核验实际码本数。
- **性能路径**：4 批有界预取、固定页内存异步传输、正负成对检测、波形叶梯度分离回传、`foreach` Adam/EMA 与 CPU 编解码重叠执行；每 100 步更新各分支 `performance.json`（会话平均耗时、窗口 P50/P95、剩余训练时长与峰值显存）。

## 环境要求与运行

环境要求：Ubuntu 22.04 x86_64、Python 3.10、PyTorch 与 torchaudio 2.1.0 cu121，具备 `gcc`、`ffmpeg`、`flock`；建议预留 60 GiB 磁盘空间。父目录需提供 `.offline`、`weights/encodec_24khz-d7cc33bc.th`、`dataset/bank.npy`、`dataset/mixed.npy`。

```bash
cd training_source_code
bash run_queue.sh 0 1 2
tail -F runs/xattnmark-73k/queue.log runs/xattnmark-73k/preflight.log
```

脚本已内置 `nohup` 与 `flock`，切勿额外嵌套 `nohup` 覆盖日志。默认优先缩短总工期；若希望所有补测先派发再调度末两组消融，使用：

```bash
STRICT_INFERENCE_FIRST=1 bash run_queue.sh 0 1 2
```

相同启动命令可断点续跑（每次重启会复验数据和 GPU 环境，需保持源码、配置及 `RUN_ID` 一致）；指定全新 `RUN_ID` 可启动独立运行。如需主动停机：

```bash
kill -TERM "$(cat runs/xattnmark-73k/queue.pid)"
```

## 调度流程与产物

1. **启动预检**：以独立临时模型校验初始化哈希、全部编辑、梯度路径、59k 断点恢复、质量平衡与 EMA。预检允许小 FFT 配合 64 个 Mel 频带产生空滤波器警告，数值与梯度须为有限值；预检日志中的 `59000` / `59001` 为临时测试步号，正式训练均从 0 步开始。
2. **主线与消融**：三卡依次运行 `full`、`no_temporal`、`no_gamma`（各 73,000 步并独立评测）。`10k` 自动输出健康报告并快照；指标偏低仅告警，数值异常或波形失控会中断对应分支。每 500 步保存检查点（另存 250 步及里程碑），`checkpoint_last.pt` 原子替换，编号文件优先硬链接。
3. **补测与回填**：`full` 完训后立即执行主评测，空闲卡并行消费 137 项补测任务。默认根据 `durations.json` 与实测长任务比例动态估算剩余补测时长，满足条件时逐步回填 `no_crossattn`、`no_tf`。补测全部完成后在 CPU 打包。
4. **回传产物**：全部归档位于 `returns/`，包括 `*-full.tar.gz`、`*-supplement.tar.gz`、`*-summary.tar.gz`、四份消融报告及五份 `*-ema.tar.gz` 独立推理包。运行状态见 `runs/<RUN_ID>/queue_status.json`。
5. **独立推理**：解压任意 `*-ema.tar.gz` 至单独目录，进入 `report/` 后执行：

```python
from infer import load

model = load("cuda")
y, bits = model.watermark(x, bits)  # x: [B, 1, 16000], bits: [B, 16]
out = model.detector(y)             # out["detection_prob"], out["msg_logits"]
```

多秒音频按 1 秒切分、尾部补零并重复同一消息，检出阈值按验证协议确定。

## 评测与补充评测口径

同一 73k Full EMA 与独立 AudioSeal 官方 16-bit 基线，使用 MusicCaps 100 条音频 × 每条 100 个消息 × 16 项编辑。主评测在 `N = 100 / 1000 / 10000` 顺序用户池上执行，检出后按最小汉明距离归因（并列取均匀期望）。

- **表 5**：补充 `N = 10`（每条覆盖十人，仅 MusicCaps）。
- **表 13**：`N = 10000` 配对消息与载体（不做检测门控），给出 McNemar 与 Wilcoxon 检验结果。
- **图 9**：67 档编辑强度；默认强度阈值为主口径，另报逐档独立验证 Youden 阈值、检测率与 AUC。变速档保留实际长度由适配器分块；EnCodec 核验实际码本数；AAC 与 MP3 独立编码，图中为请求码率，预检记录含封装开销的 5 秒平均实测码率。
- **图 10c/d**：水印强度 `α` 取 `0` 到 `1.5`，三池各 16 档（`α = 1` 复用主评测）。
- **图 1 / 图 15**：SNR 从 `10` 到 `50 dB`（步长 `5 dB`），报告目标与实测 SNR、共同有效 PESQ、检出数、有效编辑数、条件归因与联合率。
- **表 8**：`2 / 10 / 100 / 1000` 用户池各 100 片段，覆盖无搜索与两档粗细网格（速度 `0.8`–`1.25`）。尾段检测均值排除补零，候选分数为分段检测概率加消息概率标准差的均值；记录正负逐候选轨迹、有效长度、补零量、耗时、误报与归因。
- **图 11 / 12 与表 12**：两方法波形/频谱对比、1k EMA 惩罚系数可视化，以及 `batch = 1 / 16` 下的参数量、有效/等效 FLOPs（每 MAC 计 2 次运算）、事件计时、墙钟与吞吐（20 次预热后测 100 次，训练速度取前 100 步）。

137 项补测拆分为 67 个强度档、45 个非默认 `α` 组合、18 个 SNR 组合与 7 个其他任务；每项独立封签校验，失败自动重试一次。

## 本地验证

```bash
python tests/test_queue.py
python tests/test_integration.py
python -m xattnmark.preflight <tmp_dir> --local
```

若修改了本目录内任意受控文件，需同步更新 `SHA256SUMS` 并使用新的 `RUN_ID`。
