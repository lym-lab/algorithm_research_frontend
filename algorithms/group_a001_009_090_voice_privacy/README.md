# 第 A001-009-090 组算法与后端服务模块

本目录为第 A001-009-090 组（面向零样本语音克隆的主动隐私保护与多语匿名化复现及增强）的完整后端与算法实现，可直接在本 Fork 仓库内独立安装、测试并启动，对接仓库根目录的课程统一前端。

## 目录结构

```text
algorithms/group_a001_009_090_voice_privacy/
├── start_backend.py       # 跨平台一键启动脚本（提供 /health 与 /api/process）
├── requirements.txt       # 默认核心依赖入口（指向 requirements/core.txt）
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

1. **拉取上游基线代码（`third_party/`）**：
   ```bash
   python setup_third_party.py
   ```
   自动拉取并锁定三篇官方上游提交：`wxzyd123/E2E-VGuard@f303c1d`、`NoobCodeNameless/Enkidu@93c388e`、`DigitalPhonetics/speaker-anonymization@0e688e4`（`codeswitching` 分支含 `IMSToucan@dab8fe99`）。
2. **安装 Python 3.10 依赖**：
   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows:     .\.venv\Scripts\Activate.ps1
   pip install -r requirements/torch_cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
   pip install setuptools==75.6.0
   pip install -r requirements.txt
   pip install --no-build-isolation openai-whisper==20231117
   pip install --force-reinstall --no-deps numpy==1.23.5 huggingface_hub==0.25.2 transformers==4.44.2
   ```
3. **还原离线权重（`checkpoints/`）**：
   - 从百度网盘下载 12.33 GB 离线权重包（提取码 `xsnq`，链接见仓库根目录 `README.md`），按包内 `RESTORE_GUIDE.txt` 解压至本目录，然后运行 `python tools/patch_styletts2_config.py`。
4. **启动服务**：
   ```bash
   python start_backend.py --device cpu --port 8000
   ```
   有 NVIDIA GPU 时可将 `--device cpu` 改为 `--device cuda`。启动后访问 `http://127.0.0.1:8000/health` 确认服务就绪，即可直接通过仓库根目录的前端调用 `http://127.0.0.1:8000/api/process`。

## 运行单元测试

```bash
pytest -q tests
```
