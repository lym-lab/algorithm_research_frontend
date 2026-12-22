# 第 XX 组：语音匿名化（Speaker Anonymization）

> 待填写：请把本文件中的「第 XX 组」「成员待填」等占位内容替换为真实信息。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 XX 组 |
| 选题名称 | 语音匿名化（Speaker Anonymization） |
| 成员 | 成员待填：姓名、GitHub 用户名与分工 |
| 方法 ID | `speaker_anonymization` |
| 本组仓库与提交分支 | https://github.com/wsy060314/algorithm_research_frontend ，分支 `submission` |

本方法对上传的语音进行说话人匿名化：同时缩放基频（F0）与共振峰（Formant），
在不破坏可懂度的前提下改变说话人声学特征，输出 WAV 音频。

## 2. 论文与代码来源

- 论文：*Distinguishable Speaker Anonymization Based on Formant and Fundamental Frequency Scaling*
- 使用的声码器 baseline：WORLD（pyworld 0.3.5），librosa 作为备用后端
- 本组算法代码位置：`anonymize.py`（核心算法）、`app.py`（HTTP 服务）
- 第三方依赖：pyworld、parselmouth、librosa、soundfile、numpy、FastAPI、uvicorn

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| F0 提取、清音插值与 alpha 缩放 | 已完成 | `anonymize.py:_extract_f0 / _interp_f0_to_world` |
| SP 频谱包络频率轴压缩（共振峰缩放） | 已完成 | `anonymize.py:_warp_spectral_envelope` |
| WORLD 分析/合成主流程 | 已完成 | `anonymize.py:_reconstruct_with_pyworld` |
| `/health`、`/anonymize` HTTP 接口 | 已完成 | `app.py`，实测返回 200 |
| React 前端方法页接入 | 已完成 | `public/methods/speaker_anonymization.json` |
| A/B/C 方案、反馈补偿、柔和高频滚降实验 | 已完成 | `phase2_diagnosis.py`、`phase3_experiment.py`、`phase4_experiment.py` |
| 实验总结报告与图表 | 已完成 | `final_experiment_summary/` |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | audio/*，WAV/FLAC 等 | 是 | 单文件最大 25 MB |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `alpha` | number | 0.5（0.1–1.0） | F0 与共振峰统一乘以 alpha；值越小匿名化越强 |
| `gender` | select | male / female | 设定 F0 提取范围（male 75–300 Hz，female 100–500 Hz） |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `anonymized.wav` | WAV | 匿名化后的语音 |

## 5. 环境与安装

- 已验证环境：Windows，Python 3.13，Node.js 22+，npm
- 主要 Python 依赖：pyworld 0.3.5、numpy、parselmouth、soundfile、fastapi、uvicorn
- 依赖文件：`requirements.txt`
- 权重：**本项目使用 WORLD 声码器，不含深度学习模型权重，无需下载或网盘链接**

```bash
pip install -r requirements.txt
npm install
```

## 6. 启动与运行

1. 启动算法服务（后端监听 `127.0.0.1:8080`）：

   ```bash
   python app.py
   ```

2. 启动前端（默认 `http://127.0.0.1:5173`）：

   ```bash
   npm run dev
   ```

3. 浏览器打开方法页：

   ```text
   http://127.0.0.1:5173/#/methods/speaker_anonymization
   ```

4. 上传 `public/samples/speaker_anonymization/input.wav`，alpha 默认 0.5，点击“开始处理”，
   结果音频会在页面预览并支持下载。健康检查：`http://127.0.0.1:8080/health` 返回 `{"status":"ok"}`。

> 提示：女声样例可用 alpha=0.5；男声建议 alpha=0.7，alpha=0.5 时低频男声可懂度明显下降。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 女声样例 | `public/samples/speaker_anonymization/input.wav` | `public/samples/speaker_anonymization/output_alpha05.wav` | alpha=0.5, gender=male | F0 约减半、共振峰下移 |

完整实验指标与频谱对比见 `final_experiment_summary/`。

## 8. 验证与已知限制

- 已执行测试：`/health`、`/anonymize`、alpha=1.0/0.5/0.1 合成、A/B/C 与反馈补偿对比。
- 当前接口在本地启动后可用（前端 5173，后端 8080）。
- 已知限制：男声在 alpha=0.5 下可懂度差；未做主观听感（AB/MOS）测试；实验基于单个样本。

## 9. 附加文档

- [最终实验总结报告](final_experiment_summary/final_report.md)
- [第二阶段诊断报告](phase2_diagnosis_results/diagnosis_report.md)
- [第三阶段 A/B/C 对比报告](phase3_experiment_results/experiment_report.md)
- [第四阶段反馈补偿报告](phase4_results/experiment_report.md)
