# 第 A008 组：音色水印实验

## 1. 小组与项目

| 信息 | 内容 |
| --- | --- |
| 组号 | A008 |
| 选题 | 音色水印实验 |
| 成员与分工 | 零兆媛（GitHub：Anyakwi），负责环境配置、模型推理、实验与平台接入 |
| 方法 ID | `group_a008_timbre` |
| Fork | [Anyakwi/algorithm_research_frontend](https://github.com/Anyakwi/algorithm_research_frontend) |
| 提交分支 | `a008_timbre_submission` |

本项目使用音色水印编码器为语音嵌入固定消息，再用解码器提取消息。水印保留情况可辅助研究语音克隆的来源，单次匹配率无法直接证明克隆。

## 2. 论文与代码来源

- Liu 等，*Detecting Voice Cloning Attacks via Timbre Watermarking*，NDSS 2024。[论文](https://arxiv.org/abs/2312.03410) · [正式版](https://www.ndss-symposium.org/wp-content/uploads/2024-200-paper.pdf)
- [作者代码版本 c41e7d7](https://github.com/TimbreWatermarking/TimbreWatermarking/tree/c41e7d75637f162d462ef2159acc5149b6c8071a)。模型与原始代码归原作者所有，请遵循上游许可与引用要求。
- [算法服务](algorithms/group_a008_timbre/server.py) · [配置脚本](algorithms/group_a008_timbre/configure.py) · [依赖](algorithms/group_a008_timbre/requirements-adapter.txt) · [方法配置](public/methods/group_a008_timbre.json) · [实验记录](docs/a008_experiments.md)。

本组完成预训练模型推理、扰动测试与 HTTP 适配。完整训练及论文全量评测尚未执行。

## 3. 输入、输出与参数

| 输入 | 类型 | 必填 | 限制 |
| --- | --- | --- | --- |
| audio | WAV | 是 | 0.5～12 秒，最多 20 MB，采样率 8～96 kHz，1～8 声道 |

| 参数 | 类型 | 默认值 / 范围 | 含义 |
| --- | --- | --- | --- |
| operation | select | embed / extract | 嵌入返回 WAV，提取返回 JSON |

固定使用 `results/wmpool.txt` 第一行消息。报告包含目标位、提取位和匹配率。上传音频会转为单声道并重采样到模型采样率。

## 4. 环境与安装

已在华为云 ModelArts 的 Tesla P100 16 GB、Python 3.9.11、PyTorch 2.1.0+cu121、torchaudio 2.1.0 环境验证上游推理。Node.js 需 22 或更新的 LTS 版本。平台 HTTP 适配需按下述步骤单独启动。CPU 推理速度尚未测量。

先获取作者仓库及可信的预训练水印检查点，放到 `watermarking_model/results/ckpt/pth/`。模型文件不随本仓库分发，获取方式见[作者说明](https://github.com/TimbreWatermarking/TimbreWatermarking/tree/c41e7d75637f162d462ef2159acc5149b6c8071a/watermarking_model)。仅加载可信权重。

在本仓库根目录执行，替换路径和检查点文件名。

```bash
git clone https://github.com/TimbreWatermarking/TimbreWatermarking.git
git -C TimbreWatermarking checkout c41e7d75637f162d462ef2159acc5149b6c8071a
export TIMBRE_MODEL_DIR="$PWD/TimbreWatermarking/watermarking_model"
```

先按[上游依赖说明](https://github.com/TimbreWatermarking/TimbreWatermarking/blob/main/watermarking_model/README.md)准备独立 Python 环境。使用上述 PyTorch 镜像时保留匹配的 torch 和 torchaudio，跳过 requirements 中这两项。

```bash
grep -vE '^(torch|torchaudio|pypesq)==' "$TIMBRE_MODEL_DIR/requirements.txt" > /tmp/timbre-requirements.txt
python -m pip install -r /tmp/timbre-requirements.txt
CFLAGS="-fcommon" python -m pip install pypesq==1.2.4
python algorithms/group_a008_timbre/configure.py "$PWD/TimbreWatermarking" your_checkpoint.pth
```

配置脚本保留已有 local 配置，请核对 `config/model.local.yaml` 的 `test.model_name`。本地模型目录需要 `results/wmpool.txt`。若需从零安装 PyTorch，使用 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)选择匹配版本。

## 5. 启动与第一次处理

终端一运行算法服务，保持运行。

```bash
python algorithms/group_a008_timbre/server.py
```

默认监听本机 `127.0.0.1:7891`。终端二在本仓库运行前端。

```bash
npm install
npm run dev
```

打开终端打印的地址，在方法集合选择“音色水印实验”，上传 WAV，选择“嵌入水印”并开始处理。播放或下载结果。再上传结果并选择“提取水印”，查看 JSON 报告。

默认允许本机 Vite 5173 和预览 4173 的来源。若前端端口不同，用 `TIMBRE_ALLOWED_ORIGINS` 设置逗号分隔的完整来源。服务仅监听回环地址。华为云 Notebook 与本机浏览器分处不同机器时，需另行配置受控 SSH 端口转发；本仓库默认地址适用于服务与浏览器在同一机器的情况。

按 Ctrl+C 停止服务。结果只在服务内存中暂存，最长 15 分钟，重启后清空。取消浏览器等待后，已开始的推理可能继续完成。服务串行执行模型推理，耗时取决于设备与音频长度。

## 6. 样例与结果

[作者公开样例页](https://timbrewatermarking.github.io/samples.html)展示 LJ001-0001 的原始语音和 wm-1 语音。配置引用作者托管文件，保留来源。样例用于听感对比，作者的 wm-1 标记可能与本组默认消息不同。上传自己的音频可执行本组默认 wm0 推理。

本组两段同源语音的原始条件匹配率分别为 60%、80%，嵌入后均为 100%。20 dB 噪声下嵌入样本为 90%、100%。作者 VITS wm0 检查点生成的三个样本在所测条件下均为 100%。缺少无水印训练的 VITS 对照，尚不能估计误报率。

## 7. 验证与限制

已执行 `npm test`，6 项通过；`npm run build` 通过。A008 方法配置及默认参数通过平台契约校验。作者样例的两个 WAV 地址返回 HTTP 200。上游模型在 ModelArts 推理及独立网页中已验证。平台 HTTP 适配尚未在具备权重的环境完成端到端联调，需按上述步骤检查真实输入、播放与下载。默认接口仅供本机演示，不应直接暴露公网。

## 8. 附加入口

- [实验记录](docs/a008_experiments.md)
- [平台使用说明](docs/使用说明.md)
- [算法接入规范](docs/算法接入规范.md)
