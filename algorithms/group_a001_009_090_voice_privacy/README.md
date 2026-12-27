# 第 A001-009-090 组算法与后端服务模块

本目录为第 A001-009-090 组（面向零样本语音克隆的主动隐私保护与多语匿名化复现及增强）的完整后端与算法实现，可直接在本 Fork 仓库内独立安装、测试并启动，对接仓库根目录的课程统一前端。

## 目录结构

```text
algorithms/group_a001_009_090_voice_privacy/
├── run_all.py             # 跨平台一键初始化并同时启动前后端脚本（推荐入口）
├── setup_third_party.py   # 拉取三篇论文官方上游源码并建立 checkpoints 链接
├── start_backend.py       # 跨平台后端启动脚本（提供 /health 与 /api/process）
├── requirements.txt       # 默认核心依赖入口（含 Windows espeakng-loader）
├── requirements/          # 分模块依赖清单（core / a009_tts / a090 / gsv / torch_*）
├── app/
│   ├── backend/main.py    # FastAPI 推理与评测服务（兼容课程前端 /api/process）
│   └── frontend/          # 配套调试与可视化前端页面
├── src/
│   ├── core/              # 统一音频 I/O、声纹 ASV、信道攻击、客观指标与随机源管理
│   └── plugins/           # 三篇论文插件适配（a001 / a009 / a090），零修改上游源码
├── tools/                 # 评测、数据划分、权重配置修正与实验出图脚本
├── deploy/                # Linux / 华为云 ECS 部署脚本、systemd 服务模板与评测配置
├── docker/                # CPU / GPU Docker 构建配置
├── papers/                # 三篇论文结构化卡片与复现实验记录（a001 / a009 / a090）
├── data/manifests/        # 固定排序且带 SHA-256 校验的评测集清单
├── results/               # 冻结基线 JSON、L1–L4 跨信道与改进实验结果及图表
├── docs/                  # 接口说明（api.md）、数据集说明、部署指南与改进实验说明
├── tests/                 # 单元测试与平台 HTTP 契约测试
└── RESULTS.md             # 三篇论文复现与改进核心指标汇总
```

## 快速启动

### 方式 A（推荐）：一键初始化并同时启动前后端

前提：本机已安装 `Git`、`Python 3.10`、`Node.js >= 22`。

在**仓库根目录**执行：

```bash
# 1. 拉取上游源码并一键安装前后端依赖（国内网络推荐加 --mirror）
python algorithms/group_a001_009_090_voice_privacy/run_all.py --setup-only --mirror

# 2. 按仓库根目录 README.md 将百度网盘 12.33 GB 离线权重包（提取码 xsnq）解压合并至本目录
#    （若已提前解压权重，setup_third_party.py 也会自动保留已有权重并合并上游源码）

# 3. 同时启动后端（127.0.0.1:8000）与前端（127.0.0.1:5173）
python algorithms/group_a001_009_090_voice_privacy/run_all.py
```

脚本会自动完成：拉取 `third_party/` 与建立 `checkpoints` 链接 → 创建 `.venv` 并按本机是否有 GPU 自动安装 CUDA/CPU 版 PyTorch 与全部锁定依赖 → 自动修正 StyleTTS2 相对路径 → 执行前端 `npm install` → 同时启动后端（`127.0.0.1:8000`）与前端（`127.0.0.1:5173`）。常用参数：`--check-only`、`--setup-only`、`--device cpu|cuda`、`--python <Python3.10路径>`、`--frontend-only`。

### 方式 B：手动分步启动

1. **拉取上游基线代码（`third_party/`）并建立 `checkpoints` 链接**：
   ```bash
   python setup_third_party.py
   ```
   自动拉取并锁定三篇官方上游提交：`wxzyd123/E2E-VGuard@f303c1d`、`NoobCodeNameless/Enkidu@93c388e`、`DigitalPhonetics/speaker-anonymization@0e688e4`（`codeswitching` 分支含 `IMSToucan@dab8fe99`），并自动创建 `third_party/E2E-VGuard/checkpoints` 链接。
2. **安装 Python 3.10 依赖**：
   ```bash
   python3.10 -m venv .venv                           # Windows PowerShell: py -3.10 -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows:     .\.venv\Scripts\Activate.ps1
   pip install -r requirements/torch_cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
   # 若有 NVIDIA GPU（CUDA 12.1），改为：
   # pip install -r requirements/torch_cu121.txt --extra-index-url https://download.pytorch.org/whl/cu121
   pip install setuptools==75.6.0
   pip install -r requirements.txt
   pip install --no-build-isolation openai-whisper==20231117
   pip install --force-reinstall --no-deps numpy==1.23.5 huggingface_hub==0.25.2 transformers==4.44.2
   ```
3. **还原离线权重（`checkpoints/`）并自检**：
   - 从百度网盘下载 12.33 GB 离线权重包（提取码 `xsnq`，链接见仓库根目录 `README.md`），按包内 `RESTORE_GUIDE.txt` 解压至本目录，然后运行 `python tools/patch_styletts2_config.py`、`python tools/check_env.py` 与 `python tools/check_weights.py`。
4. **启动后端服务**（需在已激活 `.venv` 的终端中运行）：
   ```bash
   python start_backend.py --device auto --port 8000
   ```
   启动后访问 `http://127.0.0.1:8000/health` 确认服务就绪，即可直接通过仓库根目录的前端调用 `http://127.0.0.1:8000/api/process`。

## 运行单元测试

```bash
pytest -q tests
```
