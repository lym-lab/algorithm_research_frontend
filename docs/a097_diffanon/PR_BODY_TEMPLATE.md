## DiffAnon 语音匿名化（A097）

项目编号：A097（闭源选题）。把徐望（@miTSuri-26）独立完成 DiffAnon 单篇论文复现、扩展和平台接入。

### 成果入口

- [根 README](https://github.com/miTSuri-26/algorithm_research_frontend/blob/a097_submission/README.md)
- 方法 ID：`a097_diffanon`
- 方法配置：`public/methods/a097_diffanon.json`
- 算法源码：`algorithms/a097_diffanon/`
- 样例目录：`public/samples/a097_diffanon/`
- 项目报告与答辩材料：`docs/a097_diffanon/`、`slides/`

### 完成内容

- 复现 DiffAnon 的 RVQ codec、MPM 韵律条件、伪说话人池与条件扩散匿名化主链路。
- 实现音素/词级细粒度解耦、韵律泄露归因与门控、长音频/对话跨话轮匿名化。
- 增加课程前端方法配置和 FastAPI HTTP 接口，可上传 WAV 并下载实际生成的 WAV 与 JSON 报告。

### 验证

- [x] `npm test`（6 项通过）与 `npm run verify:diffanon`
- [x] `npm run build`（Windows，Node.js 24.21.0）
- [x] `python -m compileall -q algorithms/a097_diffanon`
- [x] 使用 `prepare_models.py --check --output` 校验本地模型目录，并以 PyTorch 2.5.1 CPU 完成样例 WAV 离线推理
- [ ] HTTP 合约测试（本机缺少 FastAPI 和 pytest）
- [ ] 在页面中使用自己的 WAV 完成一次真实处理并检查试听、下载与参数记录

### 接口状态与说明

接口默认运行于 `http://127.0.0.1:8000/process`，需要先按照根 README 准备模型并启动本地服务。课程 checkpoint 由合成语料训练，用于机制与工程闭环演示；真实语音正式评测所需数据和攻击模型不包含在成果 PR 中。模型权重、运行输出、用户上传文件和服务凭据均未提交。
