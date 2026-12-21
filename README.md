# 第n054组：A music watermarking method based on the multi-band power distribution of copyright owner's speech

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 n054 组 |
| 选题名称 | A music watermarking method based on the multi-band power distribution of copyright owner's speech |
| 成员 | 廖梓涵（Hahn-Nehsoail，分工：算法参数细化、攻击测试与跨版本实验、部署、实验数据分析与结果汇总）、徐紫晗（Han99574，分工：系统架构设计与核心模块实现、Gradio前端开发、文档撰写） |
| 方法 ID | `group_n054_audio_watermark` |
| 本组仓库与提交分支 | <https://github.com/Hahn-Nehsoail/algorithm_research_frontend/tree/group_n054_submission> |

本组方法基于版权人语音的多频带功率分布生成 63 位盲水印，嵌入音乐的低频 DWT 范数中。适用素材为单声道/立体声音乐（mp3/wav/flac，建议 1-5 分钟）和一段版权人语音（m4a/wav，5-15 秒）。目标效果是：维权时无需保存原始水印，由版权人重新录制同内容语音即可盲重建水印并与音乐中提取的水印比对，实现"语音即密钥"的音乐版权验证。

## 2. 论文与代码来源

- 论文名称：A music watermarking method based on the multi-band power distribution of copyright owner's speech
- 作者与年份：Qian Q. et al., Multimedia Tools and Applications 83:67627-67642, 2024
- 论文链接：https://doi.org/10.1007/s11042-024-18269-x
- 使用的 baseline/开源项目：本组基于论文公式自行实现，无直接复用的开源代码
- 本组算法代码位置：`algorithms/group_n054_audio_watermark/`
- 第三方许可证与引用说明：无第三方库涉及许可证问题（依赖均为 MIT/BSD 开源科学计算库）

## 3. 本组实现内容

本组完成了论文核心方法的复现，并在此基础上做了改进和平台适配：

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 语音多频带功率分布 → 63 位水印生成 | 已完成 | `step2_embed_extract_ui.py`，样例 key_version1-4.m4a 可验证 |
| 水印嵌入音乐低频 DWT 范数 | 已完成 | `step2_embed_extract_ui.py`，嵌入后 SNR > 57dB（improved） |
| 盲提取与比对（无需原始水印） | 已完成 | `step2_embed_extract_ui.py` 提取 Tab |
| 改进版：db4 小波 + 全帧冗余 + 多数表决 | 已完成 | `step2_embed_extract_ui.py`（mode=improved），抗 14 类攻击 BER 接近 0 |
| 14 类攻击鲁棒性测试 | 已完成 | `step3_attacks.py`，结果见第 8 节 |
| 跨版本语音盲重建验证 | 已完成 | 4 个录音版本互相验证，见第 7 节 |
| 平台 HTTP 接口适配 | 已完成 | Gradio API 暴露，方法配置见 `public/methods/` |

## 4. 输入、输出与参数

### 输入

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `music_file` | 音频文件（mp3/wav/flac/m4a） | 是 | 原创音乐，建议 1-5 分钟，采样率 44.1kHz |
| `speech_file` | 音频文件（m4a/wav/mp3） | 是 | 版权人语音录音，2-15 秒，内容不限但需可重复录制 |

### 参数

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | 枚举 | `improved` / `paper`，默认 `improved` | `improved`：db4 小波 + 全帧冗余嵌入 + 多数表决提取，抗噪强；`paper`：db1 小波 + 每位一帧 + 逐帧判决，忠实论文结构 |

### 输出

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 加水印音乐 | FLAC | 嵌入水印后的音乐文件，可直接播放 |
| SNR | 数值（dB） | 水印嵌入引入的信噪比，越高透明性越好 |
| BER / NC | 数值 | 同版本验证时的比特错误率 / 归一化相关系数，BER=0 且 NC=1 表示完美匹配 |

## 5. 环境与安装

### 已验证环境

- 操作系统：Windows 11（本地开发）、Ubuntu 24.04（服务器部署）
- Python：3.9（本地）、3.12（服务器 venv）
- CPU：x86_64，无 GPU 需求
- 内存：4GB 以上

### 依赖安装

```bash
# 系统依赖（Linux）
sudo apt install -y ffmpeg

# Python 依赖
pip install -r algorithms/group_n054_audio_watermark/requirements.txt
```

Windows 用户需确保 `ffmpeg` 在系统 PATH 中，或安装到 `C:\Program Files\ffmpeg\`（代码已内置常见路径兜底）。

依赖文件位置：`algorithms/group_n054_audio_watermark/requirements.txt`

## 6. 启动与运行

### 启动算法服务

```bash
cd algorithms/group_n054_audio_watermark
python step2_embed_extract_ui.py
```

启动成功后终端显示 `Running on local URL: http://127.0.0.1:7860`。

接口地址配置：在方法配置 JSON（`public/methods/group_n054_audio_watermark.json`）的 `endpoint` 字段中填写服务地址。本地运行填 `http://127.0.0.1:7860`（但本地代码没有做Gradio的适配，解析不了json的请求） ，服务器部署填 `http://120.46.93.63:7860/api/process`。（注意：平台接口由 platform_adapter 挂载，本地 Gradio 界面独立可用）

### 前端运行

```bash
# 在仓库根目录
npm install
npm run dev
```

浏览器打开终端打印的地址，在"方法集合"中搜索本组方法 ID 即可找到。

### 第一次处理

1. 选择样例素材：`music_test.mp3`（音乐）+ `key_version1.m4a`（语音）
2. 参数选择 `mode: improved`
3. 点击"开始处理"
4. 查看 SNR / BER 指标，下载加水印 FLAC

预期结果：SNR 约 57.8 dB，同版本 BER = 0，NC = 1

### 结果下载与清理

加水印文件由算法服务生成，通过前端"下载"按钮获取。本地运行时无需手动清理；服务器部署时通过 cron 每小时自动清理超过 1 小时的输出文件。

## 7. 样例与实际结果

| 样例 | 输入 | 参数 | 观察重点 |
| --- | --- | --- | --- |
| 嵌入验证 | [music_test.mp3](public/samples/group_n054_audio_watermark/music_test.mp3) + [key_version1.m4a](public/samples/group_n054_audio_watermark/key_version1.m4a) | mode=improved | SNR > 57dB，BER = 0 |
| 跨版本验证 | 同上 + key_version2/3/4.m4a | mode=improved | 不同录音版本的 BER 在 0.22-0.44 之间 |

样例文件说明：

- `music_test.mp3`：原创测试音乐，约 3 分 34 秒，44.1kHz
- `key_version1.m4a`：用于嵌入的版权人语音（原始录音）
- `key_version2.m4a` ~ `key_version4.m4a`：同一人同一内容的不同录音版本（模拟维权时重新录制）

### 攻击测试摘要（improved 模式）

| 攻击类型 | BER | 结论 |
| --- | --- | --- |
| 无攻击（原始） | 0.000 | 完美提取 |
| 加噪 30dB | 0.000 | 完全抵抗 |
| 低通 18kHz / 10kHz / 8kHz | 0.000 | 完全抵抗 |
| 重量化 0.1 | 0.000 | 完全抵抗 |
| 重采样 22.05k / 32k / 88.2k | 0.000 | 完全抵抗 |
| 裁剪 1000 点 / 裁剪头 1s | 0.000 | 完全抵抗 |
| 插入 0.5s 静音 | 0.000 | 完全抵抗 |
| MP3 128kbps | 0.500 | **失败** |
| MP3 32kbps | 0.500 | **失败** |

## 8. 验证与已知限制

### 实际执行过的测试

- 同版本嵌入-提取：improved 模式 SNR 57.81 dB，BER 0.0000，NC 1.0000
- paper 模式：SNR 70.46 dB，BER 0.0794，NC 0.8944
- 14 类攻击测试：improved 模式除 MP3 压缩外全部通过（BER = 0）
- 跨版本验证：4 个录音版本两两比对，BER 0.22-0.44

### 接口状态

- 算法服务地址：[基于语音多频带功率分布的音乐水印系统](http://120.46.93.63:7860/)
- 当前是否可用：可用
- 本地运行：`python step2_embed_extract_ui.py`，无需外部依赖

### 已知限制

- 抗 MP3 有损压缩能力弱（BER 接近 0.5），DWT 域嵌入对有损编码敏感
- 同人重录语音盲重建存在 14-28 位差异（63 位中），逐位判决下跨版本验证失败
- 未测试多声道音乐（>2ch）和极高采样率（>96kHz）场景
- 单次嵌入耗时约 3-5 秒（3 分钟音乐，CPU），取消操作即关闭终端

## 9. 附加文档

无。本文已包含完整的运行说明与验证结果。
