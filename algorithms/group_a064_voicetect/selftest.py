"""离线自检：不启动 Web 服务，直接跑算法，确认环境与代码可用。

用法（GPU 机上）：
    /opt/voicetect/venv/bin/python selftest.py /path/to/audio.wav --iters 10

它会依次完成：加载引擎 -> 预热 -> 处理一条音频 -> 打印指标。
首次预热较慢（cuDNN 固定形状调优，30~70 s），属正常现象，只付一次。
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import core


def main():
    parser = argparse.ArgumentParser(description="VoiceTect 算法离线自检")
    parser.add_argument("audio", help="输入音频路径（wav/flac/ogg/mp3）")
    parser.add_argument("--iters", type=int, default=10, help="迭代次数（自检用 10 即可）")
    parser.add_argument("--eps255", type=float, default=8, help="扰动预算，以 1/255 为单位")
    parser.add_argument("--out", default=None, help="输出目录，默认临时目录")
    args = parser.parse_args()

    engine = core.VoiceTectEngine(core.VoiceTectConfig())
    print("引擎配置：", json.dumps(engine.info(), ensure_ascii=False, indent=2))

    print("\n预热中（首次较慢，请等待）...")
    print("预热耗时：%.1f s" % engine.warmup())

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="vt_selftest_"))
    payload = engine.process(
        args.audio,
        out_dir,
        epsilon=args.eps255 / 255.0,
        num_iter=args.iters,
    )
    payload.pop("files", None)
    print("\n处理结果：")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("\n输出目录：", out_dir)


if __name__ == "__main__":
    main()
