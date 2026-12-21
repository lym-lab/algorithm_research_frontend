## 小组与选题

- 组号：第 N039 组
- 选题名称：基于 DCT-DWT-SVD 与混沌选帧的鲁棒语音数字水印
- 成员与 GitHub 用户名：李乐易（LiLeyi，学号：1120242264）
- 方法 ID：`group_n039_speech_watermark`

PR 标题格式：`第N039组-基于DCT-DWT-SVD与混沌选帧的鲁棒语音数字水印`

本 PR 用于集中查看与反馈，请保持打开，默认不合并。

## 成果入口

- 本组 Fork 仓库链接：
  https://github.com/LiLeyi/algorithm_research_frontend
- 本次提交分支：`group_n039_submission`
- 该分支根目录 README：
  https://github.com/LiLeyi/algorithm_research_frontend/blob/group_n039_submission/README.md
- 方法配置文件：`public/methods/group_n039_speech_watermark.json`
- 方法索引文件：`public/methods/index.json`
- 算法代码目录：`algorithms/group_n039_speech_watermark/`
- 独立源码仓库：
  https://github.com/LiLeyi/SpeechWatermarking
- 源码版本：
  https://github.com/LiLeyi/SpeechWatermarking/commit/154f0fd
- 样例文件：`public/samples/group_n039_speech_watermark/`

## 本组完成了什么

本组复现了论文《Secured Speech Watermarking with DCT Compression and Chaotic Embedding Using DWT and SVD》。论文作者为 Kasetty Praveen Kumar 和 Aniruddha Kanhe，发表于 2022 年 Arabian Journal for Science and Engineering。

论文 DOI：https://doi.org/10.1007/s13369-021-06431-8

已完成：

- 使用 DCT 压缩秘密语音，并按 96 个采样点分帧、每帧保留 72 个系数；
- 使用 Logistic 映射选择载体帧；
- 实现 Tent、Sine 和固定种子随机选帧方法；
- 使用二级 Haar DWT 和 SVD 嵌入、提取水印；
- 实现无攻击、AS、AWGN、LPF、RQ、RS 和 MP3 攻击实验；
- 计算 SNR、NCC、PESQ 和 ODG 指标；
- 实现加密、解密和攻击实验网页；
- 实现音频格式自动转换；
- 增加符合平台规范的 HTTP 适配接口。

平台接口：

`http://122.9.46.158:8000/api/platform/process`

接口接收 `secret_audio`、`cover_audio`、`method_id` 和 `parameters`，返回水印载体、攻击结果、恢复秘密语音和指标报告。

已知限制：

1. 论文没有公开完整源代码，SVD 系数排布、DWT 边界模式和归一化参数存在工程复现假设。
2. 当前结果与论文在 ODG、攻击后 NCC 和 PESQ 上不能保证逐项一致。
3. 在线接口当前使用 IP 地址和 HTTP，正式部署建议使用 HTTPS 域名。
4. 服务端运行过程中会产生临时文件，需要定期清理。

## 运行与验证

- 输入：秘密语音 `secret_audio` 和载体语音 `cover_audio`。
- 输出：水印载体、攻击后载体、恢复秘密语音、对照音频和 `metrics.json`。
- 主要参数：`attack`、`strength`、`map_name`。
- 环境：Python 3.12、uv、Node.js 22、FFmpeg；CPU 运行，无需 GPU。

启动平台前端：

```bash
npm install
npm run dev
```

启动算法服务：

```bash
cd algorithms/group_n039_speech_watermark
uv sync
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

样例参数：

```json
{
  "attack": "NoAttack",
  "strength": 0.5,
  "map_name": "logistic"
}
```

验证结果：

- `npm test`：6 项测试全部通过；
- `npm run build`：构建成功；
- 完成 150 组 Logistic 批量实验；
- 完成四种选帧方法对比；
- 完成无攻击、AWGN、LPF、RQ、RS、AS 和 MP3 攻击测试；
- 完成错误初值和错误辅助矩阵安全性测试。

Logistic 方法的 150 组实验平均载体 SNR 为 45.69 dB，无攻击 NCC 为 0.9962，AWGN NCC 为 0.9738，无攻击 PESQ 为 4.3807。

## 提交自查

- [x] 标题包含实际组号与明确选题，每组复用同一个成果 PR。
- [x] 已重写本组提交分支根目录的 `README.md`。
- [x] README 写明本组实现内容、输入输出、参数、环境与运行步骤。
- [x] 所有附加文档都在根目录 README 中提供了可点击入口。
- [x] 方法 JSON、索引新增项、样例和代码/版本入口完整。
- [x] 已说明真实完成情况、接口可用性、测试结果和已知限制。
- [x] 未提交模型权重、环境压缩包、用户任务文件或服务凭据。
