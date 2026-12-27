import argparse
import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path


def read_lines(path):
    rows = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(rows) != len(set(rows)):
        raise ValueError(f"清单有重复行：{path}")
    return rows


def split(root, train_list, test_ids):
    test = read_lines(test_ids)
    if len(test) != 312 or any("/" in x or "\\" in x or x.endswith(".mp4") for x in test):
        raise ValueError("测试清单应有 312 个原视频编号，不含路径和扩展名")
    paths, ids = [], set()
    for name in read_lines(train_list):
        path = (root / name).resolve()
        match = re.fullmatch(r"(.+)_\d+_\d+\.mp4", path.name)
        if Path(name).is_absolute() or not path.is_relative_to(root) or not match:
            raise ValueError(f"训练片段路径不符合约定：{name}")
        if not path.is_file():
            raise FileNotFoundError(path)
        ids.add(match[1])
        paths.append(path)
    if len(paths) != len(set(paths)):
        raise ValueError("存在重复的训练片段")
    if ids.intersection(test):
        raise ValueError(f"训练和测试编号重叠：{sorted(ids.intersection(test))[:5]}")
    if len(ids) != 98:
        raise ValueError(f"训练集应有 98 个原视频编号，实际为 {len(ids)}")
    return paths, test


def count_frames(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate,nb_read_frames",
        "-of", "json", str(path),
    ])
    video = json.loads(output)["streams"][0]
    if any(Fraction(video[key]) != 25 for key in ("avg_frame_rate", "r_frame_rate")):
        raise ValueError(f"请先将视频转为固定 25 帧/秒：{path}")
    frames = int(video["nb_read_frames"])
    if frames < 1:
        raise ValueError(f"视频没有可解码的帧：{path}")
    return frames


def check_audio(path, frames, extract):
    pcm = path.with_suffix(".pcm")
    if extract and not pcm.exists():
        subprocess.run([
            "ffmpeg", "-nostdin", "-n", "-v", "error", "-i", str(path),
            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", str(pcm),
        ], check=True)
    size = pcm.stat().st_size
    if size % 2 or size < frames * 640 * 2:
        raise ValueError(f"PCM 不足 {frames * 640} 个完整采样点：{pcm}")


def prepare(root, train_list, test_ids, extract):
    index = root / "hdtf-source-lists/cmw_train_index.json"
    test_index = root / "T005_tables/test312.json"
    for path in (index, test_index):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    paths, test = split(root, train_list, test_ids)
    rows = []
    # 采样器按累计帧数取样，保留输入清单顺序。
    for path in paths:
        frames = count_frames(path)
        check_audio(path, frames, extract)
        rows.append([path.relative_to(root).as_posix(), frames])
    for dest, records in ((index, rows), (test_index, [{"id": key} for key in test])):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(f"训练片段 {len(rows)}，训练视频 98，测试编号 {len(test)}")
    print("cmw_train_index.json SHA256", hashlib.sha256(index.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成跨模态水印训练索引")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--test-ids", type=Path, required=True)
    parser.add_argument("--extract-pcm", action="store_true", help="从视频音轨提取缺失的 PCM")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.train_list, args.test_ids, args.extract_pcm)
