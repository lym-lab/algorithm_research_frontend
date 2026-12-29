"""Copy or download the checked course-scale DiffAnon model bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "models_manifest.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, expected: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(expected["bytes"]):
        raise ValueError(f"{path.name}: 文件大小不匹配")
    actual = sha256(path)
    if actual != expected["sha256"]:
        raise ValueError(f"{path.name}: SHA-256 不匹配（{actual}）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="包含五个模型文件的本地目录")
    source.add_argument("--base-url", help="GitHub Release 等目录的 HTTPS 基础地址")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "base")
    parser.add_argument("--check", action="store_true", help="只校验输出目录，不复制或下载")
    args = parser.parse_args()
    output = args.output.resolve()

    if args.check:
        for name, expected in MANIFEST["files"].items():
            verify(output / name, expected)
        print(f"模型校验通过：{output}")
        return
    if args.source is None and not args.base_url:
        parser.error("请提供 --source 或 --base-url；已有模型可使用 --check")

    output.mkdir(parents=True, exist_ok=True)
    for name, expected in MANIFEST["files"].items():
        destination = output / name
        if destination.is_file():
            try:
                verify(destination, expected)
                print(f"已存在并通过校验：{name}")
                continue
            except ValueError:
                pass
        temporary = output / f".{name}.part"
        if args.source is not None:
            origin = args.source.resolve() / name
            if not origin.is_file():
                raise FileNotFoundError(origin)
            shutil.copy2(origin, temporary)
        else:
            base = args.base_url.rstrip("/") + "/"
            url = urllib.parse.urljoin(base, urllib.parse.quote(name))
            print(f"下载：{url}")
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        try:
            verify(temporary, expected)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(f"已准备：{destination}")

    print(f"模型准备完成（{MANIFEST['version']}）：{output}")


if __name__ == "__main__":
    main()
