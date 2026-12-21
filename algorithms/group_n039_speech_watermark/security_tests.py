"""补充论文 Sec. 4.3 的错误密钥和初值敏感性测试。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from reproduce_paper import (
    compress_secret,
    decompress_secret,
    embed,
    extract,
    logistic_locations,
    ncc,
    read_wav,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行论文安全性测试")
    parser.add_argument("--secret", type=Path,
                        default=Path("data/NOIZEUS/NOIZEUS/clean_noizeus/wav/sp01.wav"))
    parser.add_argument("--cover", type=Path, default=Path("data/USAC/Chorus.wav"))
    args = parser.parse_args()

    _, secret = read_wav(args.secret)
    cover_fs, cover = read_wav(args.cover)
    compressed, _ = compress_secret(secret)
    watermarked, key = embed(compressed, cover)
    original = decompress_secret(extract(watermarked, key))

    # 论文第4.3节第2项：y0 发生10^-10的微小误差时，提取位置应明显改变。
    wrong_key = dict(key)
    n_cover_frames = len(watermarked) // 512
    wrong_key["locations"] = logistic_locations(
        n_cover_frames, key["secret_frames"], y0=0.0520000001, r=3.95
    )
    wrong_initial = decompress_secret(extract(watermarked, wrong_key))

    # 论文第4.3节第1项：使用另一载体的辅助 U/V 矩阵进行 false-positive 测试。
    _, other_cover = read_wav(Path("data/USAC/Classical.wav"))
    other_watermarked, _ = embed(compressed, other_cover)
    false_positive = decompress_secret(extract(other_watermarked, key))

    print({
        "correct_key_ncc": ncc(secret[:len(original)], original),
        "wrong_initial_y0_ncc": ncc(secret[:len(wrong_initial)], wrong_initial),
        "false_positive_ncc": ncc(secret[:len(false_positive)], false_positive),
        "cover_sample_rate": cover_fs,
    })


if __name__ == "__main__":
    main()
