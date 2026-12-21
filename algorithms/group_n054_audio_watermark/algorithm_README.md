# 面向语音的音乐盲水印 - 算法代码

基于论文 "A music watermarking method based on the multi-band power distribution of copyright owner's speech" (Multimedia Tools and Applications, 2024) 的复现与改进。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `step2_embed_extract_ui.py` | 核心：水印生成/嵌入/提取 + Gradio Web 前端 |
| `step3_attacks.py` | 攻击鲁棒性测试脚本（14类攻击） |
| `requirements.txt` | Python 依赖 |

## 快速本地运行

```bash
# 1. 安装 ffmpeg（如在 PATH 中则跳过）
# Windows: 下载放到 C:\Program Files\ffmpeg\，将 bin 加入 PATH
# Linux: sudo apt install -y ffmpeg

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动
python step2_embed_extract_ui.py
```

浏览器打开 `http://127.0.0.1:7860`，有两个 Tab：
- **嵌入水印**：上传音乐 + 语音，选模式，执行
- **提取与验证**：上传已加水印音乐 + 新语音，盲比对

## 攻击测试

```bash
# 对加水印文件跑 14 类攻击
python step3_attacks.py --music watermarked_music.flac --embed-speech version1.m4a --mode improved

# 附加 MP3 压缩攻击
python step3_attacks.py --music watermarked_music.flac --embed-speech version1.m4a --mode improved --mp3 --mp3-bps 32
```

## 注意事项

- `gradio` 必须锁 4.26.0（更高版本有大文件下载 bug，代码中已带补丁）
- 采样率统一为 44.1kHz，非 44.1kHz 输入会自动重采样
- 输出 FLAC 文件名带 8 位随机后缀，互不覆盖
