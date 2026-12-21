"""批量运行论文复现实验，并生成 CSV 和 JSON 结果。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from reproduce_paper import (
    attacks,
    compress_secret,
    decompress_secret,
    embed,
    extract,
    mp3_attack,
    ncc,
    odg_score,
    pesq_score,
    read_wav,
    snr,
    write_wav,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量运行语音水印论文复现实验")
    parser.add_argument("--secret-dir", type=Path,
                        default=Path("data/NOIZEUS/NOIZEUS/clean_noizeus/wav"))
    parser.add_argument("--cover-dir", type=Path, default=Path("data/USAC"))
    parser.add_argument("--out", type=Path, default=Path("result/batch_results"))
    parser.add_argument("--max-pairs", type=int, default=150,
                        help="最多测试多少组秘密语音和载体音频组合")
    parser.add_argument("--map", dest="map_name",
                        choices=["logistic", "tent", "sine", "random"],
                        default="logistic", help="选帧方法")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    secrets = sorted(args.secret_dir.glob("sp*.wav"))
    covers = sorted(args.cover_dir.glob("*.wav"))
    pairs = [(s, c) for s in secrets for c in covers][:args.max_pairs]
    if not pairs:
        raise FileNotFoundError("没有找到秘密语音或载体音频 WAV 文件。")

    rows = []
    temp_root = Path(tempfile.mkdtemp(prefix="speech_watermark_batch_"))
    for index, (secret_path, cover_path) in enumerate(pairs, 1):
        print(f"[{index}/{len(pairs)}] {secret_path.name} + {cover_path.name}")
        secret_fs, secret = read_wav(secret_path)
        cover_fs, cover = read_wav(cover_path)
        compressed, compression = compress_secret(secret)
        watermarked, key = embed(compressed, cover, map_name=args.map_name)
        recovered = decompress_secret(extract(watermarked, key))
        peaq_dir = temp_root / str(index)
        peaq_dir.mkdir(parents=True, exist_ok=True)
        watermarked_path = peaq_dir / f"{index}_watermarked.wav"
        write_wav(watermarked_path, cover_fs, watermarked)

        # 论文第4.2.1节式(19)：载体不可感知性；第4.2.2节式(20)：秘密语音 NCC。
        base = {
            "secret": secret_path.stem,
            "cover": cover_path.stem,
            "frame_map": args.map_name,
            "cover_snr_db": snr(cover[:len(watermarked)], watermarked),
            "cover_odg": odg_score(cover_path, watermarked_path),
            "no_attack_ncc": ncc(secret[:len(recovered)], recovered),
            "no_attack_pesq": pesq_score(secret, recovered, secret_fs),
            "secret_frames": compression["frames"],
        }
        for attack_name, attacked in attacks(watermarked, cover_fs).items():
            attacked_path = peaq_dir / f"{index}_{attack_name}.wav"
            write_wav(attacked_path, cover_fs, attacked)
            attacked_recovered = decompress_secret(extract(attacked, key))
            base[f"{attack_name}_odg"] = odg_score(cover_path, attacked_path)
            base[f"{attack_name}_ncc"] = ncc(secret[:len(attacked_recovered)], attacked_recovered)
            base[f"{attack_name}_pesq"] = pesq_score(secret, attacked_recovered, secret_fs)
        mp3_dir = peaq_dir / "mp3"
        mp3 = mp3_attack(watermarked, cover_fs, mp3_dir)
        if mp3 is not None:
            mp3_recovered = decompress_secret(extract(mp3, key))
            base["MP3_ncc"] = ncc(secret[:len(mp3_recovered)], mp3_recovered)
            base["MP3_pesq"] = pesq_score(secret, mp3_recovered, secret_fs)
            base["MP3_odg"] = odg_score(
                cover_path, mp3_dir / "attack_MP3.wav"
            )
        rows.append(base)
        del watermarked, recovered, compressed, key, secret, cover
        gc.collect()

    shutil.rmtree(temp_root, ignore_errors=True)

    fields = list(rows[0])
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    numeric = {}
    for k in fields:
        if k in {"secret", "cover"}:
            continue
        values = [row[k] for row in rows
                  if isinstance(row[k], (int, float)) and not isinstance(row[k], bool)]
        if values:
            numeric[k] = float(np.mean(values))
    report = {"pairs": len(rows), "mean": numeric, "details": rows}
    (args.out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"pairs": len(rows), "mean": numeric}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
