# 第T007组：TaintedPixels——可见性约束下的人脸视频保护复现

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 T007 组 |
| 选题名称 | TaintedPixels：可见性约束下的人脸视频保护复现（Can Tainted Pixels Expose Deepfake Videos?） |
| 成员 | 王清香（学号后四位 1084，GitHub：[chelstryingsmth](https://github.com/chelstryingsmth)）：保护算法实现与调试、数据集准备、配对实验、消融实验和检测器评估。<br>薛学刚（学号后四位 1085，GitHub：[justinwills](https://github.com/justinwills)）：数据集准备、MuseTalk 生成实验、前后端与检测器集成、华为云 ECS 部署及功能测试。 |
| 方法 ID | taintedpixels |
| 本组仓库与提交分支 | [TaintedPixels](https://github.com/chelstryingsmth/TaintedPixels)，`main` 分支；本说明依据提交 [c28b441](https://github.com/chelstryingsmth/TaintedPixels/commit/c28b441) |

本组复现一种面向人脸视频的主动保护方法：在源视频发布前加入受可见性约束的结构化蓝色通道扰动，尽可能保留画面质量和原始音频，并检验后续唇形驱动伪造是否更容易被检测。适用素材为具有清晰人脸的短视频。本组完成核心保护管线、MuseTalk 成对生成实验、四种检测模型集成和独立网页研究平台；实际实验尚未证实保护能够稳定提升下游伪造检测效果。

## 2. 论文与代码来源

- 复现论文：Juan Hu、Shaojing Fan、Sanjay Saha、Marc Herrera、Terence Sim，*Can Tainted Pixels Expose Deepfake Videos?*，2026，arXiv 预印本：[2608.27492](https://arxiv.org/abs/2608.27492)。
- 生成与检测 baseline：

  | 项目 | 来源及本组使用版本 |
  | --- | --- |
  | MuseTalk | [官方仓库](https://github.com/TMElyralab/MuseTalk)，1.5 版，用于离线音频驱动生成 |
  | NPR | [官方仓库](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)，使用 NPR.pth 预训练权重 |
  | DeepFake Detector V2 | [Hugging Face 模型](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)，使用本地保存的模型及预处理配置 |
  | LipFD | [官方仓库](https://github.com/AaronComo/LipFD)，使用 ckpt.pth 与配套 CLIP 权重 |
  | Xception-c40 | [FaceForensics++ 官方仓库](https://github.com/ondyari/FaceForensics)，full/xception/full_c40.p 转换为数值权重 NPZ |

- 本组代码：[保护模块](https://github.com/chelstryingsmth/TaintedPixels/tree/c28b441/protect)、[评估模块](https://github.com/chelstryingsmth/TaintedPixels/tree/c28b441/eval)、[系统代码及版本](https://github.com/chelstryingsmth/TaintedPixels/tree/c28b441)。
- 数据来源：[RAVDESS（Livingstone 与 Russo，2018）](https://zenodo.org/records/1188976)；[FaceForensics++（Rössler 等，ICCV 2019）](https://arxiv.org/abs/1901.08971)。
- 第三方许可证与引用：各项目源码及权重遵循其上游许可证、模型使用条款和数据集授权。本组未重新授权第三方素材；仅在许可范围内开展教学研究，分发前须检查相应条款。部分第三方下载时的精确提交号未单独记录，不声称已实现逐版本完全复现。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 空间高频先验、周期性蓝色通道扰动、面部软掩码 | 已完成 | [protect/](https://github.com/chelstryingsmth/TaintedPixels/tree/main/protect)，使用短视频和模块测试 |
| 运动自适应调节、投影 Adam 优化、扰动与可见性约束 | 已完成（核心思路复现） | [configs/default.yaml](https://github.com/chelstryingsmth/TaintedPixels/blob/main/configs/default.yaml)、[protect/](https://github.com/chelstryingsmth/TaintedPixels/tree/main/protect)，完整及三种消融配置 |
| 视频导出及原音频保留 | 已完成 | [protection_service.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/protection_service.py)，已生成可播放 MP4 |
| MuseTalk 成对生成 | 已完成（离线） | RAVDESS 25 对生成视频；另开展 FF++ 5 对补充试验 |
| NPR、DeepFake V2 检测 | 已完成 | [detection_service.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/detection_service.py)，视频帧采样及得分统计 |
| LipFD 补充检测 | 已完成（受输入格式限制） | [lipfd_service.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/lipfd_service.py)，独立 Linux 环境 |
| Xception-c40 检测适配 | 已完成 | [xception_service.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/xception_service.py)，276 个权重张量严格加载、Haar 人脸裁剪及 40 视频独立评估 |
| 视觉质量、消融实验、检测评估 | 已完成（报告规模） | [实验结果目录](https://github.com/chelstryingsmth/TaintedPixels/tree/main/docs/experimental_results) |
| 独立网页及 API | 已完成 | [main.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/main.py)、[static/](https://github.com/chelstryingsmth/TaintedPixels/tree/main/static)，保护、检测、研究结果页面 |
| 华为云 ECS 与服务持久化 | 已完成 | [deployment/](https://github.com/chelstryingsmth/TaintedPixels/tree/main/deployment)，systemd、Nginx HTTPS 认证及 GPU 推理 |
| 课程统一平台的方法注册 | 本地接入已完成 | 已实现方法配置、HTTP 适配器与实际视频处理 |
| 原论文全部攻击工具及人眼实验 | 部分完成 | 本组主要使用 MuseTalk，未完成全部伪造方式及原论文规模的人眼研究 |

## 4. 输入、输出与参数

### 输入

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `file`（POST /protect） | MP4、AVI、MOV、MKV、WEBM | 是 | 单个非空视频，最大 500 MiB；推荐清晰人脸 MP4 |
| `file`（POST /detect） | MP4、AVI、MOV、MKV、WEBM | 是 | 单个非空视频，最大 500 MiB；LipFD 须为 5 秒、25 FPS、125 帧且含音频 |
| 对比视频（网页） | 同上 | 否 | 可选第二个视频，网页分别调用检测接口并展示比较结果 |
| 驱动音频（离线 MuseTalk） | WAV | 成对生成时必填 | 实验音频使用 16 kHz 单声道；成对视频使用同一驱动音频，不是网页保护接口参数 |

RAVDESS 配对实验目标规格为 512×512、25 FPS、5 秒。该规格用于实验标准化，并非所有网页保护/检测请求的固定时长要求。

### 参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `detector` | 字符串 | npr；可选 npr、deepfake-v2、lipfd、xception-c40 | 选择检测模型 |
| `frames` | 整数 | 20；1–200 | 视频采样帧数（非 LipFD） |
| `batch_size` | 整数 | 8；1–32 | 推理批大小（非 LipFD） |
| 判定阈值 | 浮点数 | 0.5（实验固定值） | 根据检测得分判断是否达到伪造阈值；不是已校准概率 |
| `protection.epsilon` | 浮点数 | 0.25（本组配置） | 扰动约束 |
| `protection.gaussian_sigma` | 浮点数 | 1.0 | 高频先验 |
| `protection.patch_size` / `patch_stride` | 整数 | 96 / 32 | 局部区域大小与步幅 |
| `protection.stripe_period` | 浮点数 | 2.0 | 周期扰动参数 |
| `optimization.learning_rate` | 浮点数 | 0.009 | 优化学习率 |
| `optimization.max_steps` | 整数 | 120 | 优化步数上限 |

网页保护接口无需额外参数，使用上述 YAML 默认配置；离线 CLI 可传入配置文件。保护参数的其他取值范围未系统验证，不将其作为已验证范围。

### 输出

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 保护视频 | MP4 | 加入受约束扰动的源视频，保留已有原音频 |
| 保护结果 | JSON | 任务状态、输出文件名、处理帧数及运行报告 |
| 检测结果 | JSON | 检测器、得分、伪造率、采样数量、预测及模型限制；LipFD 返回窗口得分 |
| 实验记录 | CSV / PNG / TXT | PSNR、SSIM、LPIPS、运行时间及分类指标、配对分析和可视化 |
| Research 页面 | JSON / HTML | 读取已保存的实验结果，不是实时重跑所有实验 |

## 5. 环境与安装

| 环境 | 已验证配置 |
| --- | --- |
| 本地 Windows | Python 3.10.22、RTX 4060 Laptop GPU、PyTorch 2.0.1+cu118 |
| 华为云 ECS | Ubuntu 22.04 LTS、8 vCPU、约 62 GiB 可见内存、Tesla V100 32 GB、Python 3.10.12、NVIDIA 驱动 470.223.02 |
| 主环境 | PyTorch 2.0.1+cu118、TorchVision 0.15.2+cu118、NumPy 1.23.5、OpenCV 4.9.0.80、Transformers 4.39.2、FastAPI、Uvicorn、FFmpeg |
| LipFD 独立环境 | PyTorch 2.1.0+cu118、TorchVision 0.16.0+cu118、NumPy 1.25.2、librosa 0.10.1 |

以上为已验证设备配置，不是最小硬件要求；尚未完整验证 CPU 模式及最低内存、显存需求。ECS 实际 CUDA 张量运算已通过，尽管 nvidia-smi 显示 CUDA 11.4，而 PyTorch 使用 cu118 构建。

依赖文件：[Linux 主环境](https://github.com/chelstryingsmth/TaintedPixels/blob/main/deployment/requirements-ecs.txt)、[LipFD Linux 环境](https://github.com/chelstryingsmth/TaintedPixels/blob/main/deployment/requirements-lipfd-ecs.txt)、[Windows 主环境](https://github.com/chelstryingsmth/TaintedPixels/blob/main/requirements-windows-final.txt)、[MuseTalk 独立环境](https://github.com/chelstryingsmth/TaintedPixels/blob/main/requirements-musetalk-final.txt)。

### Ubuntu 安装步骤

以下以已测试的 /srv 目录布局为例，使用具有相应目录权限的账户执行。CUDA 驱动需提前安装并通过 nvidia-smi 检查。

```bash
sudo apt update
sudo apt install -y git python3-venv ffmpeg libgl1 libglib2.0-0
sudo mkdir -p /srv/taintedpixels /srv/tp-work
sudo chown "$(id -un):$(id -gn)" /srv/taintedpixels /srv/tp-work
git clone -b main https://github.com/chelstryingsmth/TaintedPixels.git /srv/taintedpixels
cd /srv/taintedpixels
export TP_WORK_ROOT=/srv/tp-work
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r deployment/requirements-ecs.txt --extra-index-url https://download.pytorch.org/whl/cu118
python -c "import torch, cv2, fastapi; print(torch.__version__); print(torch.ones(3, device='cuda'))"
```

LipFD 单独安装，以免与主环境冲突：

```bash
python3 -m venv "$TP_WORK_ROOT/.venv-lipfd"
"$TP_WORK_ROOT/.venv-lipfd/bin/python" -m pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 --index-url https://download.pytorch.org/whl/cu118
"$TP_WORK_ROOT/.venv-lipfd/bin/python" -m pip install -r deployment/requirements-lipfd-ecs.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

### 模型及外部文件

- 模型压缩包：`taintedpixels_model_weights.zip`。
- [百度网盘下载](https://pan.baidu.com/s/1yE68DiwAQuOq0k8w4J0LVQ)，提取码：`zmxs`。
- **重要：**当前 README 记录了模型包下载地址和服务端所需文件路径，但尚未对压缩包内部文件清单、文件数量及校验和完成独立核验。因此，不应仅凭压缩包名称认定其中包含下方列出的全部模型、上游源码和缓存。下载后请先解压并逐项核对；缺少的第三方源码、权重或历史 CSV 需按本节说明另行获取。

```text
/srv/taintedpixels/
  third_party/NPR-DeepfakeDetection/
    networks/
    NPR.pth
  results/
    visual_check/paired_quality_metrics_full.csv
    syncnet/syncnet_results_full.csv
    temporal_check/optical_flow_results.csv
/srv/tp-work/
  restored/taintedpixels/models/
    deepfake_detector_v2/
      config.json
      preprocessor_config.json
      model.safetensors
    xception_c40/xception_c40_weights.npz
  FaceForensics-official/classification/network/xception.py
  LipFD/
    detect_video.py
    checkpoints/ckpt.pth
  .venv-lipfd/
  cache/
  temp/
/srv/results/
  paired_experiment/detector_results_full.csv
  roc_auc_summary.csv
  api_protected/
```

需另行准备 LipFD 完整上游代码、配套 CLIP 权重并使用 [deployment/lipfd/](https://github.com/chelstryingsmth/TaintedPixels/tree/main/deployment/lipfd) 的 Linux 适配文件。NPR、FaceForensics++ 源码同样需按上游授权取得。MuseTalk 1.5 的模型与环境仅用于离线生成实验，不是网页启动的必要条件。以上五份历史 Research CSV 文件曾部署至 ECS，并非全部已随 Git 仓库提交；缺失时研究摘要无法完整加载。

## 6. 启动与运行

### 6.1 启动算法服务、配置接口

```bash
cd /srv/taintedpixels
source .venv/bin/activate
export TP_WORK_ROOT=/srv/tp-work
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

浏览器打开 [本地首页](http://127.0.0.1:8001)。预期显示 TaintedPixels 首页；访问 [API 文档](http://127.0.0.1:8001/docs) 查看实际接口参数。以下命令可验证服务：

```bash
curl -f http://127.0.0.1:8001/health
curl -f http://127.0.0.1:8001/api/experiment-summary
```

健康接口返回健康状态，不等同于全部模型已经加载。Research 摘要需恢复第 5 节对应 CSV 文件。

| 接口 | 功能 |
| --- | --- |
| GET / | 首页 |
| POST /protect | 上传单个视频并执行保护 |
| POST /detect | 上传视频并执行检测 |
| GET /protect/download/{filename} | 下载生成的保护 MP4 |
| GET /api/experiment-summary | 读取配对研究结果 |
| GET /docs | 查看接口结构 |

### 6.2 前端启动与方法入口

本项目前端为 HTML/CSS/JavaScript 静态页面，由 FastAPI 同时托管，无需单独安装 Node.js 依赖或启动 npm。打开首页，选择 Protection（保护）、Detection（检测）或 Research（研究）。

**公网演示地址：**

- 公网 IP：`1.94.193.166`
- HTTPS 网站：[https://1.94.193.166](https://1.94.193.166)
- 演示账号：由薛学刚通过钉钉私下提供；README 不公开账号或密码。
- **服务器运行时间：ECS 不会 24/7 全天候运行。**服务器可能处于关机状态；演示前必须先登录华为云控制台手动启动 ECS，并确认相关服务（如 Nginx、FastAPI）已正常运行后，再访问上述公网 IP。服务器关机期间，网站和 API 均无法访问。请提前安排开机时间，避免验收时无法连接。
- 可用性：仅在 ECS 开机、服务正常且访问方网络可达时可用。公网 IP 若因云服务器配置变化而调整，应同步更新本 README。
- 证书提示：网站使用自签名 TLS 证书。正式演示前应由管理员通过可信渠道确认指纹；不要在未核验证书时输入账号密码。

已配置 systemd 持久化及 Nginx 反向代理：

```bash
sudo systemctl start taintedpixels.service nginx
sudo systemctl is-active taintedpixels.service nginx
curl -f http://127.0.0.1:8001/health
nvidia-smi
```

新服务器需先按 [systemd 配置](https://github.com/chelstryingsmth/TaintedPixels/blob/main/deployment/taintedpixels.service) 和 [Nginx 示例](https://github.com/chelstryingsmth/TaintedPixels/blob/main/deployment/nginx.conf.example) 完成服务账户、目录权限、证书及认证设置，再启用服务。

### 6.3 第一次运行

1. 准备经授权的 5 秒、25 FPS、含音频的人脸 MP4（例如 RAVDESS 短片），保存为 input.mp4。
2. 进入 Protection 页面，上传视频，执行 Run Experimental Protection，等待结果并下载保护视频。
3. 进入 Detection 页面，上传已知真实和已知伪造视频，选择 Xception-c40 或 NPR / DeepFake V2 比较，采样 20 帧；LipFD 仅支持特定格式。
4. 进行保护效果比较时，使用同一真实源视频及其保护版本，经相同驱动音频生成的两份 MuseTalk 伪造视频。两份视频均为已知伪造，比较得分不等同于证明真实性或保护有效性。

亦可通过 HTTP 运行（在服务所在主机执行）：

```bash
curl -f -F "file=@input.mp4" http://127.0.0.1:8001/protect
curl -f -F "file=@input.mp4" -F "detector=xception-c40" -F "frames=20" -F "batch_size=8" http://127.0.0.1:8001/detect
```

### 6.4 结果、下载及清理

保护结果保存于 /srv/results/api_protected/。可通过网页下载按钮或 /protect/download/返回的文件名 下载 MP4。检测结果以 JSON 返回。上传过程生成的临时输入由接口 finally 块清理，已生成的保护视频保留到管理员手动清理。下载和确认结果后，可根据任务 ID 仅删除对应的输出文件；不应删除模型、缓存或历史实验结果。尚未实现用户主动取消 GPU 任务的可靠机制。

### 6.5 配置与离线入口

- 算法参数配置：[configs/default.yaml](https://github.com/chelstryingsmth/TaintedPixels/blob/main/configs/default.yaml)。
- 课程统一平台配置：[taintedpixels.json](public/methods/taintedpixels.json)
- 离线保护与单元测试：

```bash
python -m unittest discover -s tests -v
python -m protect.run --input input.mp4 --output protected.mp4 --config configs/default.yaml
```

- Xception 评估入口：[eval/evaluate_xception_c40.py](https://github.com/chelstryingsmth/TaintedPixels/blob/main/eval/evaluate_xception_c40.py)，需准备 FF++ 测试子集及已记录的人脸裁剪缓存；代码中的路径配置与模型资产须对应。


### 课程统一平台接入

- 方法 ID：taintedpixels
- 方法配置：[taintedpixels.json](public/methods/taintedpixels.json)
- HTTP 适配器：[taintedpixels_api.py](adapters/taintedpixels_api.py)
- 本地接口：http://127.0.0.1:8010/process
- 样例输入：[input.mp4](public/samples/taintedpixels/input.mp4)
- 样例输出：[output.mp4](public/samples/taintedpixels/output.mp4)

在已配置算法依赖的 Python 环境中，
将 TP_SOURCE_ROOT 设置为算法源码目录，
将 TP_WORK_ROOT 设置为工作目录。

启动适配器：

```bash
python -m uvicorn adapters.taintedpixels_api:app --host 127.0.0.1 --port 8010
```

另开终端启动前端：

```bash
npm install
npm run dev
```

已完成本地视频处理与结果导出验证。
npm test 六项测试全部通过，npm run build 成功。
当前课程平台适配器仅支持本地访问，尚未部署公网接口。
样例为 MuseTalk 生成视频的保护处理演示，
不代表已证明下游检测效果的稳定提升。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| RAVDESS MuseTalk 配对样例 clip_001 | [RAVDESS 数据源](https://zenodo.org/records/1188976)，项目内原始 clip_001 的具体媒体直链尚未提供 | 实际生成文件 clip_001_original_musetalk.mp4 / clip_001_protected_musetalk.mp4；[结果与限制说明](https://github.com/chelstryingsmth/TaintedPixels/blob/main/docs/experimental_results/FINAL_EXPERIMENT_CONCLUSIONS.txt)（非 MP4 下载） | 同一驱动音频；5 秒、25 FPS | 两份生成视频均为伪造 |
| FF++ c40 真实视频 114.mp4 | [FF++ 数据申请入口](https://github.com/ondyari/FaceForensics)，original_sequences/youtube/c40/videos/114.mp4 | [实际逐视频得分 CSV](https://github.com/chelstryingsmth/TaintedPixels/blob/main/docs/experimental_results/detector_improvement/xception_c40/xception_video_scores.csv) | Xception-c40、20 帧、Haar、阈值 0.5 | 真值为真实，得分 0.995451，误判为伪造 |

课程平台已提供对应的输入及输出视频样例，具体链接见课程统一平台接入说明。公开展示须符合素材授权。

### RAVDESS 25 对配对生成实验

| 检测器 | 原始源生成视频 | 保护源生成视频 |
| --- | ---: | ---: |
| NPR（平均帧级伪造率） | 0.0% | 0.0% |
| DeepFake V2（平均帧级伪造率） | 99.8% | 99.8% |
| LipFD（视频级得分） | 低分 | 低分，平均配对变化约 +2.01×10⁻⁶ |

NPR 与 V2 的伪造率分别存在低端和高端饱和现象，LipFD 得分变化缺乏实际意义。FF++ 另 5 对试验未证实阈值检测率提高。

### FF++ 源视频视觉质量消融（4 个片段 × 4 种配置）

| 配置 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | 平均耗时 (s) |
| --- | ---: | ---: | ---: | ---: |
| 完整方案 | 37.9545 | 0.96063 | 0.002316 | 66.50 |
| 去面部分配 | 37.9857 | 0.96065 | 0.002326 | 66.62 |
| 去运动调节 | 37.9568 | 0.96062 | 0.002358 | 27.99 |
| 去可见性损失 | 27.2599 | 0.70709 | 0.106941 | 66.63 |

移除可见性损失后 PSNR 下降约 10.69 dB，说明其对源画面质量具有重要作用。该实验不能证明保护后伪造更容易被检测。

### FF++ c40 独立检测基准（20 真 + 20 假，20 帧/视频）

| 配置 | 准确率 | 召回率 | 特异度 | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPR | 50.00% | 0% | 100% | 0% | 43.25% |
| V2 全帧 | 50.00% | 100% | 0% | 66.67% | 57.75% |
| V2 人脸裁剪 | 52.50% | 5% | 100% | 9.52% | 48.00% |
| Xception-c40 + Haar | 57.50% | 100% | 15% | 70.18% | 64.00% |

Xception 检出 772/800 张采样帧的人脸（96.5%）；20 个伪造均被检出，但 17 个真实视频被误报，误报率 85%。本组该配置表现相对最好，仍不适合作为单独可靠的真实性判断依据。该基准不是 TaintedPixels 保护前后配对实验。

## 8. 验证与已知限制

- 实际执行的测试：保护模块单元测试（12 月 18 日六项选定测试通过）、视频帧和音频导出检查、FF++ 16 次消融、RAVDESS 25 对配对生成、FF++ 5 对补充试验及 40 个视频独立检测基准；Xception 严格权重加载和 GPU 前向测试通过。
- 服务验证：ECS 上 FastAPI、网页保护导出、四种检测模型推理、Research API 和 HTTPS 认证已进行功能测试。LipFD 曾在服务器重启后遇到 CUDA 初始化错误，后续已有成功复测记录。当前服务器是否开机并未在本次说明编写时重新验证。
- 耗时：RTX 4060 Laptop GPU 上完整消融方案平均约 66.50 秒/片段（四段约 8 秒视频）；V100 上 LipFD 单个 5 秒视频的服务账户测试约 36.86 秒、10 个窗口。不同素材、网络、设备及首次加载权重的耗时有差异；LipFD 子进程配置超时 300 秒。没有正式验证任务取消及并发压力上限。
- 已知限制：样本量较小，生成方式主要为 MuseTalk；检测器存在高误报与饱和问题；Haar 裁剪与官方 Dlib 流程不完全一致；LipFD 的标签语义和更广泛适用性有待验证；历史研究 CSV 及外部模型资产需另行准备；缺乏大规模人眼评价及完整官方协议复现。
- 最终结论：本组完成核心方法的工程复现与可运行研究系统，视觉质量实验支持可见性损失的重要性，但未获得足以证明下游保护增益的稳定证据。本项目仅供教学与探索性研究。

## 9. 附加文档

- [详细英文技术 README（固定版本，保留原说明）](https://github.com/chelstryingsmth/TaintedPixels/blob/c28b441/README.md)
- [安装说明 INSTALL.txt](https://github.com/chelstryingsmth/TaintedPixels/blob/main/INSTALL.txt)
- [方法映射 method_map.md](https://github.com/chelstryingsmth/TaintedPixels/blob/main/docs/method_map.md)
- [实现说明 implementation_notes.md](https://github.com/chelstryingsmth/TaintedPixels/blob/main/docs/implementation_notes.md)
- [实验记录 experiment_log.md](https://github.com/chelstryingsmth/TaintedPixels/blob/main/experiment_log.md)
- [最终实验结论及全部实验数据](https://github.com/chelstryingsmth/TaintedPixels/tree/main/docs/experimental_results)
- [消融实验视觉质量实际 CSV](https://github.com/chelstryingsmth/TaintedPixels/blob/main/docs/experimental_results/ablation_visual_quality.csv)
- [检测器改进与完整对比结果](https://github.com/chelstryingsmth/TaintedPixels/tree/main/docs/experimental_results/detector_improvement)
- [ECS 部署配置](https://github.com/chelstryingsmth/TaintedPixels/tree/main/deployment)
- [实验报告 PDF](https://github.com/chelstryingsmth/TaintedPixels/blob/main/王清香1084_薛学刚1085_TaintedPixels可见性约束下的人脸视频保护复现.pdf)
- [实验验收 PPT](https://github.com/chelstryingsmth/TaintedPixels/blob/main/TaintedPixels实验验收PPT%20王清香1084%20薛学刚1085.pptx)
