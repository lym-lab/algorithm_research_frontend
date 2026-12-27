# -*- coding: utf-8 -*-
"""根据 public/samples/a076_audio_watermark/marked.wav 生成并校验 T01–T06 裁剪音频。

用法（在 crop_samples 目录下运行）：
    py make_crops.py

说明：
- 所有文件均按时间区间从 marked.wav 裁剪，采样点精确，不经过任何压缩或其他处理。
- 已存在的文件不会被覆盖，只报告其与重新生成的结果是否逐字节一致。
- 文件不存在时才会创建。
"""
import io
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 脚本位于 algorithms/a076_audio_watermark/crop_samples/，仓库根目录是上三级
MARKED = HERE.parents[2] / "public" / "samples" / "a076_audio_watermark" / "marked.wav"

# 文件名: (起始秒, 结束秒)
CASES = {
    "T01_uncut.wav":            (0, 30),   # 未裁剪
    "T02_remove_start_10s.wav": (10, 30),  # 删除开头 10 s
    "T03_remove_end_10s.wav":   (0, 20),   # 删除结尾 10 s
    "T04_middle_10s.wav":       (10, 20),  # 仅保留中间 10 s
    "T05_beginning_10s.wav":    (0, 10),   # 仅保留开头 10 s
    "T06_ending_10s.wav":       (20, 30),  # 仅保留结尾 10 s
}


def crop_bytes(src, start_s, end_s):
    """从 src 中截取 [start_s, end_s) 秒，返回完整 WAV 文件的字节内容。"""
    with wave.open(str(src)) as r:
        sr = r.getframerate()
        r.setpos(int(start_s * sr))
        frames = r.readframes(int((end_s - start_s) * sr))
        params = r.getparams()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams(params)
        w.writeframes(frames)
    return buf.getvalue()


def main():
    if not MARKED.exists():
        print("未找到 marked.wav：", MARKED)
        return
    for name, (a, b) in CASES.items():
        data = crop_bytes(MARKED, a, b)
        out = HERE / name
        if out.exists():
            if out.read_bytes() == data:
                status = "已存在，与重新生成的结果逐字节一致"
            else:
                status = "已存在，但与重新生成的结果不一致"
        else:
            out.write_bytes(data)
            status = "已创建"
        print(f"{name}（{a}–{b} s）：{status}")


if __name__ == "__main__":
    main()