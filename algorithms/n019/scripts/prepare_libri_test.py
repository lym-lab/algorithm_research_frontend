import argparse
import re
import tempfile
from pathlib import Path

import soundfile as sf


def read_index(root):
    entries = {}
    for subset, count in (("enrolls", 438), ("trials_f", 734), ("trials_m", 762)):
        folder = root / "data" / f"libri_test_{subset}"
        lines = (folder / "wav.scp").read_text(encoding="utf-8").splitlines()
        durations = dict(line.split() for line in (folder / "utt2dur").read_text().splitlines())
        if len(lines) != count or len(durations) != count:
            raise ValueError(f"{folder} 应包含 {count} 条录音")
        for line in lines:
            key, path = line.split(maxsplit=1)
            if not re.fullmatch(r"\d+-\d+-\d+", key) or key in entries:
                raise ValueError(f"语句编号无效或重复：{key}")
            if path != f"data/libri_test/wav/{key}.wav":
                raise ValueError(f"请解压原始 VPC 清单，路径不符：{path}")
            entries[key] = float(durations[key])
    if len({k.split("-")[0] for k in entries}) != 40:
        raise ValueError("说话人数量应为 40")
    return entries


def prepare(root, test_clean, wav_dir):
    entries = read_index(root)
    out = root / "data/libri_test/wav"
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"输出目录已存在，请使用新的工作目录：{out}")
    if test_clean:
        sources = {}
        for key in entries:
            speaker, chapter, _ = key.split("-")
            sources[key] = test_clean / speaker / chapter / f"{key}.flac"
    else:
        sources = {}
        for path in wav_dir.rglob("*.wav"):
            if path.stem not in entries:
                continue
            if path.stem in sources:
                raise ValueError(f"找到多份同名录音：{path.name}")
            sources[path.stem] = path
    missing = [k for k in entries if k not in sources or not sources[k].is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 条录音，首条为 {missing[0]}")

    # 全部分区校验通过后再写入正式目录。
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "wav"
        stage.mkdir()
        for key, duration in entries.items():
            with sf.SoundFile(sources[key]) as audio:
                if (audio.samplerate, audio.channels, audio.subtype) != (16000, 1, "PCM_16"):
                    raise ValueError(f"需要 16 kHz 单声道 PCM16 音频：{key}")
                samples = audio.read(dtype="int16")
            if not abs(len(samples) / 16000 - duration) <= 0.001:
                raise ValueError(f"音频长度与 utt2dur 不符：{key}")
            sf.write(stage / f"{key}.wav", samples, 16000, subtype="PCM_16")
        stage.rename(out)
    print(f"{out}：{len(entries)} 条录音，40 名说话人")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按 VoicePrivacy 2024 清单整理 libri_test")
    parser.add_argument("--vpc-root", type=Path, default=Path("data/vpc"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--test-clean", type=Path, help="LibriSpeech 的 test-clean 目录")
    group.add_argument("--wav-dir", type=Path, help="解压后的原始测试 WAV 所在目录")
    args = parser.parse_args()
    prepare(args.vpc_root, args.test_clean, args.wav_dir)
