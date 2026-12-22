# A085 · 换了声音，还能听出原来的语气吗？

在课程算法研究平台上传一段单人英文 WAV，让模型用另一段参考录音的声音重说这句话。可以分别听原始换声、内容筛选和语气调整的结果。当前版本限教学研究，不能承诺匿名成功。

## 小组与分工

|成员|负责工作|
|---|---|
|陈浩至 [@chaojizhi200661](https://github.com/chaojizhi200661)|训练与推理实现、模型对照、内容筛选、语气实验、评测与前端接入|
|刘涛 [@sanshouliu231-cell](https://github.com/sanshouliu231-cell)|A1 最后一段云端接力训练、独立识别和听评复核、案例分析与答辩展示|

第 A085 组，选题 A085，方法 ID 为 `a085_emotion`。[本组提交分支](https://github.com/chaojizhi200661/algorithm_research_frontend/tree/feat/a085-system) · [云部署与测试记录](algorithms/a085_emotion/course/VALIDATION.md) · [依赖清单](algorithms/a085_emotion/course/requirements.txt)。

## 方法与来源

根据 Gu 等的 [A Voice Anonymization Method Based on Content and Non-content Disentanglement for Emotion Preservation](https://www.isca-archive.org/spsc_2024/gu24_spsc.pdf)（SPSC 2024，图 3）实现。训练时冻结内容编码器，从同一条源录音提取内容和整句风格，训练风格编码器与生成器重建原声。合成时换用另一位说话人的风格。按预测情绪选参考接近论文的推理思路，固定中性参考用于控制变量。

- [A1 近似复现](algorithms/a085_emotion/a_model.py)与[训练入口](algorithms/a085_emotion/a_train.py)采用 VQ-BN、SE 残差模块、GRU、GST 和 HiFi-GAN。生成部分从头训练，batch 16，Adam 初始学习率 0.001。共 239,700 步。训练池 37,093 条，包含 33,236 条 LibriTTS 以及替代英文 ESD 的 RAVDESS 和 CREMA-D。卷积、裁剪、语料和评测协议等与原论文有差异。
- [R16 工程对照](algorithms/a085_emotion/r16_train.py)改造预训练声码器，并调整学习率分组、判别器和训练配置，共 109,024 步。多项因素同时改变，不能单独归因于初始化。
- [推理与扩展](algorithms/a085_emotion/course/inference.py)把原输入和变速提取后对齐的内容特征作为候选，用 wav2vec 2.0 CTC 比较候选与原声自动转写的编辑距离。无改进则保留原版。可选的韵律后处理将原声的相对基频、响度变化部分带回合成波形。无需标准台词或人工情绪标签。

内容编码器来自 [SA-toolkit 预训练 B5](https://github.com/deep-privacy/SA-toolkit/releases/tag/hifigan_bn_tdnnf_wav2vec2_vq_48_v1)。生成器基于 [HiFi-GAN 4769534](https://github.com/jik876/hifi-gan/tree/4769534d45265d52a904b850da5a622601885777)，保留 [MIT 许可](algorithms/a085_emotion/course/LICENSE-HiFi-GAN.txt)。[VoicePrivacy 2024](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/tree/0ef5506911ca6dd142b6f713adf328051879336d) 为评测参考。[版本与偏差记录](algorithms/a085_emotion/paper_protocol.json)。前端沿用 [lym-lab 算法研究平台](https://github.com/lym-lab/algorithm_research_frontend)，见[原说明](README-platform.md)。

## 启动与复验

**现有答辩电脑**　双击 A085 项目目录下的“启动课程平台-A085.cmd”。浏览器打开 [A085 方法页](http://127.0.0.1:8877/#/methods/a085_emotion)。第一次加载权重需要等待。页面播放样例不触发推理，点击“用样例试一试”再点击“开始处理”才会运行。输出结果可以逐项播放和下载。

**独立推理包**　[百度网盘下载程序、权重和校验文件](https://pan.baidu.com/s/16L9_HDkteeWF7xYKtwyagw)（2026 年 12 月 22 日创建，30 天有效，仅限课程验收，提取码随课程报告私下提供）。新电脑请下载以下三个文件到同一目录。使用 `a085-app.zip`、`a085-runtime.zip`、`a085-runtime.sha256`。只解压前者，另两件同目录放置。实际权重约 1.90 GB，SHA256 为 `63539a225a3f42bdc6504220febb288d2ee0a5d9373bed078f46b922a1883eaf`。权重未提交到 Git。本次提交提供完整推理流程、训练核心源码和实验记录。训练用私有缓存及受限评测数据不随包提供。

**助教快速复验**　将 `a085-app.zip` 解压到一个独立目录，把另外两件放到 `serve.py` 旁。先核对上述 SHA256，再在该目录运行以下命令。仅使用来自本组的文件。无需 Node.js。Windows 使用 Python 3.12，Linux 也可使用同一套命令。

```sh
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B serve.py --open
```

仅 CPU 可将第一行的 `cu128` 换为 `cpu`。在新终端同目录运行 `python -B verify.py`。Linux 下校验清单若来自 Windows，请按[部署说明](algorithms/a085_emotion/course/DEPLOY.md)去除回车再校验。解压后的程序目录保留了部署时的说明，本页与仓库内说明更新。

**从源代码运行**　Python 3.12、PyTorch 和 torchaudio 2.8.0，配对 CUDA 12.8 或 CPU。先准备上面的推理包和校验文件，示例按相对路径，需将权重和校验文件放入仓库同级的 `runs/course1222/`。仓库根目录执行以下命令。前端使用 Node.js 和 pnpm 锁文件；已有依赖可跳过安装。

```sh
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r algorithms/a085_emotion/course/requirements.txt
pnpm install --frozen-lockfile --ignore-scripts
npm test
npm run build -- --outDir ../runs/course1222/dist
python -B algorithms/a085_emotion/course/serve.py --dist ../runs/course1222/dist --weights ../runs/course1222/a085-runtime.zip --open
```

服务启动后在另一个终端运行 `python -B algorithms/a085_emotion/course/verify.py`。它会提交四个样例、下载 WAV 和 JSON、核查双模型共用参考并测试非法输入。在执行目录生成 verified-course.json。不要把测试录音、日志或模型放进 dist。部署端的包与源码启动二选一。

## 输入、参数与结果

[方法配置](public/methods/a085_emotion.json) · [方法索引](public/methods/index.json) · [HTTP 服务](algorithms/a085_emotion/course/serve.py) · [验收脚本](algorithms/a085_emotion/course/verify.py)

|字段|默认值|含义|
|---|---|---|
|source_audio|必填|有权使用的英文 WAV，0.9–10 秒，单/双声道，8–96 kHz，最大 5 MB。转为 16 kHz 单声道|
|model|R16|A1、R16 或 pair 双模型。双模型共用同一参考录音|
|reference|female|male、female 两段固定中性参考。auto 在预测同类中选择。strong 优先选强表达|
|prosody|none|none 关闭语气后处理，pitch 调音高，energy 调响度，level 同时调整|
|seed|17|0–9999 整数，仅对预测选参有影响|

同源 `POST /process` 使用 multipart/form-data。输入为上述音频、method_id 和 parameters JSON。每次输出模型直接生成的声音、目标参考和推理报告。只有选中不同候选才增加筛选版，启用语气实验且能提取音高时才增加调整版。最多缓存 8 次结果，15 分钟过期，结束服务即清空。取消网页等待不会立即终止计算。服务默认仅监听本机，且不写入上传录音。

## 样例和验证结果

|案例|输入|预生成输出|复验设置|
|---|---|---|---|
|快速连读|[Kids](public/samples/a085_emotion/kids-input.wav)|[内容筛选后](public/samples/a085_emotion/kids-output.wav)|R16，female，none|
|女声变男声|[Dogs](public/samples/a085_emotion/dogs-input.wav)|[直接输出](public/samples/a085_emotion/dogs-output.wav)|A1，male，none|
|强怒语调|[原声](public/samples/a085_emotion/anger-input.wav)|[音高与响度调整](public/samples/a085_emotion/anger-output.wav)|R16，male，level|
|高音句首失真|[原声](public/samples/a085_emotion/high-input.wav)|[仍有错词](public/samples/a085_emotion/high-output.wav)|A1，female，none|

四组种子均为 17。音频来自 Livingstone 与 Russo 的 [RAVDESS](https://doi.org/10.5281/zenodo.1188976)，含重采样、换声和电平调整，相关衍生音频按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 使用。样例为有意挑选的开发案例。

- 固定中性参考的 112 条开发录音，仅四名源演员和两句台词。独立 Whisper tiny.en CPU 给出的整句转写正确数在内容筛选前后为 A1 89 → 97，R16 92 → 99。其中 R16 修对 9 条、改错 2 条。不能推广到任意语种。
- 16 对同人同句普通怒与强怒中，内容筛选后再调整音高和响度，强怒音高中位数更高的配对从 A1 7 → 14、R16 5 → 12。音高差中位数仅 +0.56 和 +1.08 半音，原声 +5.94。该指标直接受后处理影响，不能证明听者能辨认愤怒。
- 原始模型在混合参考池的 2,746 条 IEMOCAP 开发录音上，机器四类平均召回率为 A1 38.31%、R16 37.24%、原声 69.15%。与上述固定参考对照分开报告。受限语料不随代码发布。目标说话人四选一诊断也不能替代匿名化 EER。

## 部署边界

2026-12-22 在华为云 ECS 的 V100 32 GB 上同时部署了课程前端、推理接口、A1（239,700 步）、R16（109,024 步）和参考库。使用 SSH 私有转发从本机 8878 访问云端回环 8877。四组样例真实推理与结果下载、双模型同参考和异常输入测试通过。浏览器单独提交 Kids 样例用时 2.4 秒。服务串行推理，忙时请等上一条完成。演示后按需停机，无公开 HTTPS 地址。

现场使用独立的本机 8877 服务。可选择样例、上传 WAV 或按“录一段声音”，使用获准的英文录音，录音最晚 8 秒停止，试听后点击“开始处理”。云端模式会将提交的声音发往服务器。部署与回退方式见[部署说明](algorithms/a085_emotion/course/DEPLOY.md)。
