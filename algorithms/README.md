# 算法代码说明（A040 + A003 + A007 统一服务）

本组的三个方法共用一个 FastAPI 服务：`server/main.py` 里注册三个接入点（`/a040/process`、`/a003/process`、`/a007/process`），前端的三份方法配置只是指向不同路由。
论文原始实现**不随本仓库分发**，需要按下面第 2 步克隆到 `algorithms/repos/`（已加入 `.gitignore`）。

## 1. 目录结构

```text
algorithms/
├── server/                             FastAPI 服务（Python 3.10）
│   ├── main.py                         入口：GET /health、POST /a040/process、POST /a003/process、静态 /files
│   ├── common.py                       音频解码（torchaudio → PyAV 两级回退）、artifacts、结果目录清理
│   ├── a040_service.py                 A040 · Latent-Mark 适配器（嵌入 / 检测 / 模拟攻击）
│   ├── a003_service.py                 A003 · SampleMask 适配器（搜索式主动防御）
│   ├── a007_service.py                 A007 · AudioQR 适配器（调用 audioqr_infer.py CLI，读第一块 50 位）
│   ├── spkmask_a003.py                 A003 · SpeakerMask 实验脚本（策略推导 derive / 未见语音 test）
│   ├── calibrate_a040.py               生成 A040 校准（零分布 mu/sigma/tau），结果存 state/
│   ├── eval_a040.py                    A040 批量评测（N 条音频 × M 种攻击，出表出图）
│   ├── eval_a003.py                    A003 多说话人批量评测（复用 A003Service.process）
│   ├── bonus_chain.py                  A040 加分实验：10 条真实平台链路（MP3/AAC/AMR-NB/重采样/响度归一化…）
│   ├── make_figures.py                 处理前后波形/频谱/残差四联图
│   ├── make_compare_figure.py          七种水印方法对比图（热力图 + 柱状图）
│   ├── make_samples.py                 生成前端样例 input.wav / output.wav
│   ├── convert_audio.py                把 m4a 录音转成 wav 并分析频带
│   ├── prepare_data.py                 下载 LibriSpeech 片段（校准集 / 测试集）
│   ├── selftest_a040.py                A040 冒烟测试
│   ├── requirements.txt                额外依赖（torch 等基础依赖由 setup_a040_env.sh 装）
│   └── state/calib_snac_24_cluster_k1.5.pkl   预置校准（30 条 LibriSpeech，snac_24 / cluster / k=1.5）
├── scripts/
│   ├── setup_a040_env.sh               建 conda 环境 latentmark（Windows 手工复刻官方脚本）
│   ├── run_server.sh                   启动服务（PORT=8081 bash run_server.sh）
│   ├── parallel_get.sh                 大文件并行分段下载
│   ├── run_bench_batched.sh            七方法对比分批评测（可断点续跑）
│   └── download_a003_chou_model.sh     下载 A003 需要的 Chou 模型权重
├── patches/
│   ├── a003_acsac.diff                 对 projectcejorp/project 四个文件的兼容性补丁
│   └── a003_chou_model_config.yaml     A003 期望的 config.yaml（外层包一层 model:）
└── a007_audioqr/                       A007 · AudioQR（组员复现，IJCAI 2023）
    ├── audioqr_infer.py                独立 embed / extract 命令，输出 JSON（服务通过 CLI 调用）
    ├── train.py / evaluate_holdout.py  短训与留出集评估脚本
    ├── models.py / modules.py / ...    网络与预处理
    ├── examples/                       LJSpeech 留出片段 original.wav / watermarked.wav
    ├── metrics/                        6,000 步权重在干净/高斯噪声下的评估 CSV 与日志
    ├── results/                        现场演示的带水印 WAV 与运行转录
    ├── configs/ datasets/              配置与演示用 LJSpeech 子集
    └── weights/                        权重不随仓库提交，需从网盘下载（见下）
```

### A007 权重获取（不随仓库提交）

`weights/audioqr-6000-inference.pth`（约 252 MB，由组员在 RTX 5060、PyTorch 2.8 上训练 6,000 步得到）请从网盘下载后放到 `algorithms/a007_audioqr/weights/`：

- 网盘链接：[百度网盘 audioqr-6000-inference.pth](https://pan.baidu.com/s/1QIeqYdZgikKGtzsBcyWVfA?pwd=iarr)（提取码：iarr）
- 完整训练检查点（含优化器状态，约 757 MB）留在组员原项目 `results/a007-pilot6000/AS_model.pth`，网页推理不需要。

## 2. 拉取上游论文仓库并打补丁

```bash
cd algorithms
mkdir -p repos
git clone https://github.com/yenshan0530/Latent-Mark.git repos/Latent-Mark
git -C repos/Latent-Mark checkout 300a5509659b94afaba9da723cae32bb40e92969
git clone https://github.com/projectcejorp/project.git repos/a003
git -C repos/a003 checkout 5b1b25df417708406e57922eae8920c00d56dd06
# 应用补丁（等价于把 acsac/ 下 4 个文件替换为修复版）
git -C repos/a003 apply --directory=acsac "$(pwd)/patches/a003_acsac.diff"
# 下载 Chou 模型权重到 repos/a003/acsac/chou_model/
bash scripts/download_a003_chou_model.sh
```

> `repos/a003/acsac` 目录名必须叫 `a003`：`a003_service.py` 默认从 `../repos/a003/acsac` 读取数据。

补丁内容（`a003_acsac.diff`，原文件备份为 `*.orig`）：

| 文件 | 改动 | 原因 |
| --- | --- | --- |
| `inference.py` | `chous_infer` 里硬编码的 `.to('cuda')` 改为跟随模型所在设备；autovc 同理 | 允许 CPU 运行（无 GPU 时） |
| `data_utils.py` | `librosa.filters.mel / stft / istft` 位置参数改为关键字；`torch.load(..., map_location=device)`；设备判断加 `device_count()>0` | 适配 librosa 0.11 与 torch 2.1 |
| `defense.py` | `fsen_list` 为空时停止搜索并打印提示；支持 `max_epochs` | 原代码在 b_num 较小或窗口耗尽时 `IndexError` |
| `parameters.py` | 新增 `--max_epochs`（限制搜索轮数）、`--tau`（README 误写的别名） | 控制耗时 / 兼容 README 命令 |

另有一处环境内修补（不进补丁）：`resemblyzer/audio.py` 中 `np.bool` → `bool`（numpy 1.24+ 已移除）。

## 3. 环境安装

已验证：Windows 11、Python 3.10（conda env `latentmark`）、torch 2.1.0+cu121、CUDA 可用（RTX 4060 Laptop 8 GB，驱动 566.36）。

```bash
bash scripts/setup_a040_env.sh          # 建环境、装 torch 2.1 cu121、snac、fastapi 等（Windows 路径）
# 若不在 Windows 或路径不同，按脚本里的步骤手工装即可，核心版本：
#   python=3.10, torch==2.1.0+cu121, torchaudio==2.1.0+cu121, torchvision==0.16.0+cu121
#   snac, numpy<2 (实测 1.26.4), soundfile, librosa, PyAV(av), fastapi, uvicorn, python-multipart
#   matplotlib, pandas, tabulate, opencv-python-headless==4.10.0.84, webrtcvad-wheels, inflect, Unidecode
#   Resemblyzer==0.1.3 --no-deps
# A003 对比实验还会用到（可选）：
#   audioseal==0.1.8, wavmark==0.0.3, descript-audio-codec==1.0.0, silentcipher==1.0.5 --no-deps, pydub
# A007 推理（在同一环境已实测可跑，只多装两个小包）：
#   torch-audiomentations==0.12.0, torchmetrics==1.8.2
#   组员原始环境为 Python 3.12 + torch/torchaudio 2.8.0（CPU 或 cu128），requirements 见 a007_audioqr/requirements-a007.txt
#   服务侧可设 A007_PYTHON 指向该环境的解释器；默认用当前服务解释器（latentmark 环境已验证）。
```

模型权重（都不随仓库提交）：

- **SNAC 24/32/44 kHz**：首次运行时经 `hf-mirror.com`（默认 `HF_ENDPOINT=https://hf-mirror.com`）自动下载。
- **Chou's AdaIN-VC**：`bash scripts/download_a003_chou_model.sh`（34 MB，NTU 服务器直链 + attr.pkl）。
- **DAC 16k/44k、AudioSeal、WavMark、SilentCipher**：跑 `eval` / `run_bench_batched.sh` 时才需要，脚本内注释写了缓存位置。

## 4. 启动

```bash
PORT=8081 bash scripts/run_server.sh
```

> Windows 上 8000 端口常被系统保留（Hyper-V 保留段 7981–8080），所以用 8081；`public/methods/*.json` 的 `endpoint` 也是 8081。
> 已部署华为云 ECS（`g6.xlarge.4`，1×T4 16 GB，Ubuntu 22.04），公网地址 `http://119.3.237.70:8081`，三份 JSON 已指向该地址；云端用 `scripts/voice-protect.service`（systemd，开机自启）托管，依赖安装见 `scripts/build_cloud2.sh`。

端点：

- `GET /health` → `{"status":"ok","methods":["a040_latentmark","a003_voiceguard","a007_audioqr"]}`
- `POST /a040/process` · `multipart`：`input_file`、`method_id`、`parameters`（JSON 字符串）
- `POST /a003/process` · `multipart`：`input_file`、`content_file`（可选）、`method_id`、`parameters`
- `POST /a007/process` · `multipart`：`input_file`、`method_id`、`parameters`（`mode`=embed/extract，`bits`=50 位）
- 产物：`server/outputs/<12位hex>/`，URL 形如 `/files/<hex>/<name>`（相对地址，按接口地址解析）

首次请求 A040 前需要校准（仓库已带一份 `state/calib_snac_24_cluster_k1.5.pkl`，无需重算）：

```bash
python server/calibrate_a040.py --audio_dir <30 条干净语音目录> --view snac_24
```
