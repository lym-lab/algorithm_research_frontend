# 录音隐私保护——防克隆、说话人匿名与长录音内容匿名

## 成员与分工
- 成员一：鬲钰林（学号后4位：1777），负责防克隆扰动实验、说话人匿名流程和声纹相似度分析。
- 成员二：闫文嘉（学号后4位：3494），负责内容匿名、网页接入、压缩对照实验和汇报材料整理。

## 选题与论文来源
本组复现三个开源项目并完成轻量实验：
1. AntiFake: Using Adversarial Audio to Prevent Unauthorized Speech Synthesis（CCS 2023）
   - 论文：https://doi.org/10.1145/3576915.3623209
   - 代码：https://github.com/WUSTL-CSPL/AntiFake
2. Speaker Anonymization with Phonetic Intermediate Representations（Interspeech 2022）
   - 论文：https://arxiv.org/abs/2207.04834
   - 代码：https://github.com/DigitalPhonetics/speaker-anonymization
3. Content Anonymization for Privacy in Long-form Audio
   - 论文：https://arxiv.org/abs/2510.12780
   - 代码：https://github.com/caggazzotti/long-form-speech-anonymization

本组实现为轻量版本，保留研究代码接口；第三方来源与许可证见 `algorithms/group_voice/LICENSE-Apache.txt` 及各项目原仓库。

## 本组实现内容
- 防克隆：`protect.py` 对波形做迭代扰动，对比随机打乱扰动与优化扰动的声纹相似度。
- 说话人匿名：`speech.py` 用 Vosk 识别英文，再由 eSpeak NG 固定声线朗读，支持先校正转写稿。
- 内容匿名：通过规则删除常见口头语并简化部分表达，保留关键事实。
- 网页演示：`index.html` + `data.js` 可离线试听已有结果；`app.py` 提供本地处理服务。
- 实验记录：三组短录音与一段 69 秒拼接录音，对应结果见汇报 PPT 和 `measure.csv`、`codec.csv`、`long.txt`。

## 输入、输出及参数
- 输入：英文 PCM WAV，建议 0.5 秒以上、25 MB 以内。
- 输出：处理后的 WAV；部分流程附带声纹相似度或转写结果。
- 参数 `mode`：
  - `protect`：防克隆扰动
  - `voice`：说话人匿名
  - `content`：长录音内容匿名

## 环境与运行步骤

### 本地演示页
用 Chrome 或 Edge 直接打开 `index.html`，选择样例和方法，左右试听并下载。`data.js` 需与网页放在一起。

### 处理新录音
1. 安装 Python 3.12（Windows 勾选 py launcher），项目放在英文路径。
2. Windows 双击 `start.bat`，首次联网安装依赖；看到 `http://127.0.0.1:8765` 后用浏览器打开。
3. 选择方法，上传清晰英文 WAV，点击“开始处理”，完成后下载 WAV。
4. 退出按 Ctrl+C。Windows 脚本未在本机实测。

Linux / macOS 手动命令：
- python3.12 -m venv .venv
- source .venv/bin/activate
- pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
- pip install -r requirements.txt
- python app.py

### 实验复核
在项目目录运行：
- python test.py
- python extra.py（需要 FFmpeg 和 libmp3lame）
- python pack.py

## 模型与网盘链接
- 模型压缩包：`group_voice_models.zip`，包含 `pretrained.pt` 和 `vosk-model-small-en-us-0.15`。
- 百度网盘链接：https://pan.baidu.com/s/1URg6osELZiKlCh9WH5_mSQ?pwd=nvey
- 提取码：nvey
- 解压后放到 `algorithms/group_voice/` 对应位置，保持 `pretrained.pt` 和 `vosk-model-small-en-us-0.15` 目录结构不变。
- 原始来源：
  - `vosk-model-small-en-us-0.15`：https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
  - `pretrained.pt`：https://pypi.org/project/Resemblyzer/0.1.4/ ，许可证见 `algorithms/group_voice/LICENSE-Apache.txt`

## 输入输出样例与验证结果
样例目录：`public/samples/group_voice/`，包含：
- 样例1：`1-in.wav`、`1-protect.wav`、`1-voice.wav`、`1-content.wav`
- 样例2：`2-in.wav`、`2-protect.wav`、`2-voice.wav`、`2-content.wav`
- 样例3：`3-in.wav`、`3-protect.wav`、`3-voice.wav`、`3-content.wav`
- 长录音样例：`long-in.wav`、`long-content.wav`

主要结果：
- 防克隆：平均声纹相似度由 0.913 降至 0.539。
- 说话人匿名：三组换声后平均声纹相似度 0.636。
- 内容匿名：69 秒长录音口头语命中数由 20 降至 0。
- MP3 压缩对照：24 kbps 下保护音声纹相似度平均回升 0.0482。

## 已知限制
- 优化和评分使用同一编码器，尚未测量实际克隆成功率。
- 使用合成声线与有限样例，不能代表真人录音效果。
- 规则无法覆盖所有隐私表达。
- 仅用于课堂演示，不能保证匿名。
- - 当前为课程轻量版本实现；原版全模型推理未完整复现。华为云已部署轻量演示服务：http://120.46.158.251:8765

## 附加入口
- 算法代码：`algorithms/group_voice/`
- 方法配置：`public/methods/group_voice.json`
- 方法索引：`public/methods/index.json`
- 样例目录：`public/samples/group_voice/`
- 许可证：`algorithms/group_voice/LICENSE-Apache.txt`
- 实验记录：`algorithms/group_voice/docs/measure.csv`、`codec.csv`、`long.txt`
