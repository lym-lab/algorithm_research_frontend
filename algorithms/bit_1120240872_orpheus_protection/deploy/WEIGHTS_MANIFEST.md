# 权重与数据打包说明（网盘上传 & 华为云精简部署）

本项目在 GPU 实验服务器完整评测环境下的资产约 25 GB，但**网盘分发与华为云部署并不需要打包原始 9.7 GB 数据集**。按用途分为两档：

## 1. 华为云保护服务精简包（约 1.2 GB，仅部署 FastAPI + Gradio 保护端）

华为云上只需运行保护生成（`POST /process` 与 Gradio 页面），不需要运行黑盒攻击链（Demucs / Seed-VC / AntiFake），所需文件如下：

| 路径 | 体积 | 来源与用途 |
|---|---:|---|
| `checkpoints/bsrnn-vocals/` (`vocals.ckpt`, `hparams.yaml`) | ~300 MB | HuggingFace `crlandsc/bsrnn-vocals`，主可微分离代理 |
| `checkpoints/spk_resnetse/` | ~100 MB | HuggingFace `speechbrain/spkrec-resnet-voxceleb`，说话人编码器 |
| `repos/bsrnn/` | <5 MB | crlandsc BSRNN 网络定义源码 |
| `assets/farref_voc.wav` | ~860 KB | 已内置于仓库，默认远端参考人声 |
| `submission/samples/` | ~1.7 MB | 已内置于仓库，演示用输入/输出混音样例 |

> 其余轻量编码器权重（`torchaudio` HuBERT-Base、HF `openai/whisper-small`、`openunmix` UMX-L ~108 MB）在配置 `HF_ENDPOINT=https://hf-mirror.com` 后首次启动会自动缓存，无需手动搬运。

## 2. 百度网盘完整复现权重包（供助教复现全链路评测，约 5.5 GB）

除上述保护端权重外，若助教需运行端到端黑盒攻击链（`scripts/run_protected_eval.py`）与 60 片段基线评测，网盘额外打包：

- `checkpoints/seed-vc/`（Seed-VC v2 DiT + BigVGAN 44k 权重与 YAML 配置）
- `checkpoints/rmvpe/`（Seed-VC 基频提取器权重）
- `checkpoints/wavlm-large/`（kNN-VC / SSL 权重）
- `clips_sample_5.tar.gz`（正式表 5 个 10s 片段的三件套 `mix/voc/acc`，约 25 MB；完整 MUSDB18 数据集按 Zenodo 1117372 公开链接获取）

## 3. 在 GPU 实验服务器一键打包命令

```bash
cd <project_root>
# 1) 华为云精简部署包（~400MB 压缩后，-h 解引用符号链接）
tar -chzf /tmp/orpheus_huawei_bundle.tar.gz \
  --exclude=.git --exclude=__pycache__ --exclude=.cache \
  checkpoints/bsrnn-vocals checkpoints/spk_resnetse repos/bsrnn

# 2) 网盘完整权重 + 5 片段测试样例包（约 4 GB 压缩后）
tar -chzf /tmp/orpheus_netdisk_weights.tar.gz \
  --exclude=.git --exclude=__pycache__ --exclude=.cache \
  --exclude=repos/seed-vc/checkpoints --exclude=repos/seed-vc/examples \
  checkpoints/bsrnn-vocals checkpoints/spk_resnetse checkpoints/seed-vc checkpoints/rmvpe \
  repos/bsrnn repos/seed-vc \
  experiments/baseline/clips/AM_Contra_-_Heart_Peripheral.stem.mp4_000_*.wav \
  experiments/baseline/clips/AM_Contra_-_Heart_Peripheral.stem.mp4_001_*.wav \
  experiments/baseline/clips/Al_James_-_Schoolboy_Facination.stem.mp4_000_*.wav \
  experiments/baseline/clips/Al_James_-_Schoolboy_Facination.stem.mp4_001_*.wav \
  experiments/baseline/clips/Angels_In_Amplifiers_-_I?m_Alright.stem.mp4_000_*.wav \
  experiments/baseline/clips/Little_Chicago?s_Finest_-_My_Own.stem.mp4_001_voc.wav
```
