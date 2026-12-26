# 数据与权重下载清单（2026-12-10 实测）

> 所有链接都用 `curl -I` 实测过可达性与大小（除标注"未核实"的）。
> 国内的加速方式：**HF 走 `HF_ENDPOINT=https://hf-mirror.com`；OpenSLR 走 `openslr.magicdatatech.com` 镜像**
> （实测 3.4 MB/s vs 官方直连 35 KB/s）。
> 一键脚本：`bash deploy/fetch_datasets.sh`（核心）/ `WHAT=all`（含大件）。

---

## 一、数据集

### a001 E2E-VGuard

| 数据集 | 用途（论文位置） | 链接 | 大小（实测） | 可得性 |
| --- | --- | --- | --- | --- |
| **LibriTTS** test-clean | Table 1 主实验（24 kHz） | `https://www.openslr.org/resources/60/test-clean.tar.gz` | **1.23 GB** | ✅ 公开 |
| LibriTTS dev-clean | 验证集 | `.../60/dev-clean.tar.gz` | 1.29 GB | ✅ 公开 |
| LibriTTS train-clean-100 | 微调 TTS（课程不做训练） | `.../60/train-clean-100.tar.gz` | 7.72 GB | ✅ 公开 |
| CMU ARCTIC | 多说话人实验（Figure 4a） | `http://festvox.org/cmu_arctic/`（每个说话人一个页面：`dbs_bdl.html` 等） | 每说话人约 100 MB | ✅ 公开，但**没有打包 tarball**（`packed/` 目录已 404），只能逐说话人下载 |
| **THCHS30** | 中文多说话人（Figure 4b） | `https://www.openslr.org/resources/18/data_thchs30.tgz` | **6.45 GB** | ✅ 公开 |
| 论文的 80/20 划分脚本 | 复现划分 | — | — | ❌ **未随仓库发布**，需自己按 speaker 划分 |

### a009 Enkidu

| 数据集 | 用途 | 链接 | 大小 | 可得性 |
| --- | --- | --- | --- | --- |
| **LibriSpeech** test-clean | Table 2/4：单说话人 100 条 | `https://www.openslr.org/resources/12/test-clean.tar.gz` | **346.7 MB** | ✅ 公开（已下载并部署） |
| LibriSpeech train-clean-100 | VPC/ASV 训练 | `.../12/train-clean-100.tar.gz` | 6.39 GB | ✅ 公开 |
| 6 个 TTS 的克隆音频 | SPR/DPR 的**真值** | — | — | ❌ **不存在**：要自己跑 Speedy-Speech / FastPitch / YourTTS / Glow-TTS / Tacotron2-DDC / -DCA |

### a090 Code-Switching 匿名化

| 数据集 | 用途 | 链接 | 大小 | 可得性 |
| --- | --- | --- | --- | --- |
| **SEAME**（中英混说） | Table 3/4 核心 | `https://catalog.ldc.upenn.edu/LDC2015S04`（"Mandarin-English Code-Switching in South-East Asia"） | 约 40 h 语音 | ❌ **LDC 授权**，需会员/购买 |
| **MIAMI**（西英混说） | Table 3/4 | `https://bangortalk.org.uk/`（Bangor Miami 语料） | 约 84 h | ⚠️ 需注册同意；**是否与论文所用版本一致待核实** |
| VPC LibriSpeech / VCTK | Table 2 | `https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024`（含下载脚本与 trial 列表） | — | ✅ 公开协议 |
| VCTK-Corpus-0.92 | Table 2 的 VCTK 列 | `https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip` | 约 11 GB | ✅ 公开（实测 206 断点续传可用） |

---

## 二、权重

### a001（已全部就位，2.9 GB，`weights/manifest.json` 有 sha256）

| 权重 | 链接 | 大小 |
| --- | --- | --- |
| VITS `pretrained_ljs.pth` | Google Drive 文件夹 `1ksarh-cJf3F5eKJjLVWY0X1j1qsQqiS2`（文件 id `1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT`） | 145.6 MB |
| GPT-SoVITS `s2G2333k.pth` / `s1bert…ckpt` | `https://huggingface.co/lj1995/GPT-SoVITS` | 106 / 155 MB |
| StyleTTS2 `epochs_2nd_00020.pth` | `https://huggingface.co/yl4579/StyleTTS2-LibriTTS` | 771 MB |
| CosyVoice CAM++ `campplus.onnx` | `https://huggingface.co/FunAudioLLM/CosyVoice-300M` | 28 MB |
| WavLM-base-plus | `https://huggingface.co/microsoft/wavlm-base-plus` | 378 MB |
| wav2vec2-base-960h | `https://huggingface.co/facebook/wav2vec2-base-960h` | 361 MB |
| ECAPA-TDNN | `https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb` | 80 MB |
| Whisper base/small/medium/large-v3 | `https://openaipublic.azureedge.net/main/whisper/models/<sha>/<name>.pt`（代码里自动解析，也可用 `https://huggingface.co/openai/whisper-large-v3`） | 139 MB–3 GB |

### a009

| 权重 | 链接 | 备注 |
| --- | --- | --- |
| UFP 扰动 | **不提供**（现场优化，40 步 × N 条） | 产物 `checkpoints/a009/ufp_s40_L120_n20.npz`（460 KB） |
| ECAPA（训练目标） | 同 a001 | 已就位 |
| 另外 4 个 ASV（Table 2 需要） | **X-Vector / ResNet**：`https://huggingface.co/speechbrain/spkrec-xvect-voxceleb`、`spkrec-resnet-voxceleb`；**Cam++ / ERes2Net**：`https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common`（3D-Speaker） | ⚠️ 未下载；阈值要按各自 EER 重新定 |
| 6 个 TTS | Speedy-Speech、FastPitch（NeMo）、YourTTS / Glow-TTS / Tacotron2（Coqui `TTS`） | ⚠️ 未安装 |

### a090

| 权重 | 链接 | 大小 |
| --- | --- | --- |
| ToucanTTS / Vocoder / Aligner / GAN | `https://huggingface.co/Flux9665/ToucanTTS`（公开无 gate） | 200.8 / 124.8 / 170.3 / 1.3 MB |
| `embedding_gan_generated_vectors.pt` | — | ❌ 配置里引用但**仓库未提供** |
| Whisper-large-v3 | `https://huggingface.co/openai/whisper-large-v3` | 约 3 GB |
| 半知情 ASV | — | ❌ 需用匿名化后的 train-clean-360 自行训练 |
| IMS-Toucan 代码 | `https://github.com/DigitalPhonetics/IMS-Toucan`（分支 `MassiveScaleToucan`，22 MB） | ✅ |

---

## 三、怎么下最快（国内）

```bash
# 1) 数据集：走 magicdatatech 镜像（实测 3.4 MB/s）
bash deploy/fetch_datasets.sh          # LibriSpeech test-clean + LibriTTS test-clean
WHAT=all bash deploy/fetch_datasets.sh # 再加 THCHS30 + train-clean-100

# 2) HF 权重：走镜像
export HF_ENDPOINT=https://hf-mirror.com
python3 tools/download_weights.py

# 3) VITS 那份只能手动（Google Drive）
#    或者从已部署的机器上 scp：
scp root@<EIP>:/opt/e2e/checkpoints/VITS/pretrained_ljs.pth ./checkpoints/VITS/
```

---

## 四、拿不到的（写报告"局限"时直接用）

| 缺什么 | 为什么拿不到 | 影响 |
| --- | --- | --- |
| 微调后的 6 个 TTS checkpoint | 论文未发布 | Table 1 的 WER/SIM 六列永久不可复现 |
| AntiFake / POP / POP+ESP / SafeSpeech 的权重与评测产物 | 未随论文发布（各自仓库代码有，但训练/评测配置不同） | Table 1/2/5 的 baseline 行不可比 |
| SEAME | LDC 授权（付费） | a090 Table 3/4 的全部 |
| MIAMI 与论文一致的版本 | 论文未给具体版本号 | a090 Table 3/4 的 Spanish-English 部分 |
| 半知情 ASV | 需在匿名化数据上重训 | a090 的 EER 协议 |
| 6 个 TTS 的克隆音频 | 不存在 | a009 SPR/DPR 真值（只能用 SECS 代理） |

---

## 五、磁盘布局（2026-12-11 调整：数据搬到 D 盘）

本机把**只读的大文件**放 D 盘、**可写缓存**留在工作区，仓库里用 **目录联接（junction）** 指向 D 盘，
所以代码里的相对路径（`checkpoints/…`、`data/src/…`）完全不用改：

```
C:\Users\20106\Desktop\语音识别\e2e-vguard\
├─ checkpoints\          → [junction] D:\e2e-data\checkpoints\     2.83 GB（权重，只读）
├─ data\src\             → [junction] D:\e2e-data\data-src\        数据集（用户自行下载）
├─ data\manifests\          评测清单（小文件，随仓库走）
└─ .cache\                  可写缓存：hf / whisper / a009(UFP)
```

| 路径 | 在哪 | 大小 | 为什么 |
| --- | --- | --- | --- |
| `checkpoints/` | **D 盘** | 2.83 GB | 权重体积大、运行时只读 |
| `data/src/` | **D 盘** | 按需 | 数据集体积大 |
| `.cache/hf` | C 盘工作区 | 805 MB | transformers 会往里写 lock/缓存，必须在可写卷 |
| `.cache/whisper` | C 盘工作区 | 139 MB | whisper 下载/校验要写 |
| `.cache/a009` | C 盘工作区 | 0.4 MB | UFP 训练产物要写 |

**为什么要拆**：Windows 上 junction 指向工作区之外时，沙箱/权限模型通常只允许**读**，
写入（HF 缓存、whisper 权重、UFP 缓存）会被拒绝——所以把"会写的东西"放回 `.cache/`（工作区内）。

重建这个布局（换机器时）：

```powershell
# 1) D 盘建目录并搬过去（或直接让下载器指到 D）
mkdir D:\e2e-data\checkpoints; mkdir D:\e2e-data\data-src
robocopy .\checkpoints D:\e2e-data\checkpoints /E /MOVE
robocopy .\data\src    D:\e2e-data\data-src    /E /MOVE

# 2) 建联接
cmd /c mklink /J .\checkpoints D:\e2e-data\checkpoints
cmd /c mklink /J .\data\src    D:\e2e-data\data-src

# 3) 校验（读得到就行，写由 .cache 承担）
python tools/check_weights.py      # 期望 ALL OK
```

仓库内已附 `deploy/link_data_drive.ps1`，一键完成上面三步。

---

## 六、云服务器上的旧清单（供对照，服务器 2026-12-11 已关机）

```
/opt/e2e/checkpoints/            # 2.9 GB，13 个文件，sha256 已登记
├─ VITS/pretrained_ljs.pth                 145.6 MB
├─ GSV/base_models/…                       249 MB
├─ StyleTTS2/base_models/…                 771 MB
├─ CosyVoice/base_models/…/campplus.onnx    28 MB
├─ wavlm/                                  378 MB
├─ wav2vec2-base-960h/                     361 MB
├─ whisper/base.pt                         139 MB
├─ ecapa/                                   80 MB
└─ a009/ufp_s40_L120_n20.npz               460 KB

/opt/e2e/data/src/LibriSpeech/test-clean/  358 MB（说话人 4446 的 100 条已建 manifest）
```

