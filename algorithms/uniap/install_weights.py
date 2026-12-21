"""Verify and unpack the course weights without overwriting other checkpoints."""
import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

EXPECTED = "568adce035001f83ce00521b0c02778a486002f2f4497db3320c2013212b9070"
ROOT = Path(__file__).resolve().parent


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive
    with archive.open("rb") as stream:
        if digest(stream) != EXPECTED:
            raise SystemExit("权重包 SHA-256 不匹配，请重新下载 UniAP-weights-v1.zip。")
        stream.seek(0)
        with zipfile.ZipFile(stream) as bundle:
            pending = []
            for name in bundle.namelist():
                target = ROOT / name
                if target.resolve() != target:
                    raise SystemExit(f"目标路径含符号链接，请改用干净目录：{target}")
                if target.exists():
                    with target.open("rb") as old, bundle.open(name) as new:
                        if digest(old) != digest(new):
                            raise SystemExit(f"已有不同版本，已停止安装：{target}")
                else:
                    pending.append(name)
            for name in pending:
                target = ROOT / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as src, target.open("xb") as dest:
                    shutil.copyfileobj(src, dest)
    print("权重校验通过：DeepSpeech 0.9.3 和 10 个 UniAP 检查点已就绪。")


if __name__ == "__main__":
    main()
