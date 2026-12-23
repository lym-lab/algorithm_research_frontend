#!/usr/bin/env python3
"""Download and SHA-256 verify every weight file the A045 backend needs.

Sources are the author release v0.2.0-latent600 and Meta's official AudioSeal
base checkpoints (hf-mirror.com with huggingface.co as fallback). Existing files
with a matching size and hash are kept, so the script is safe to re-run.
"""
import argparse
import hashlib
import importlib.util
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_BASE = (
    "https://github.com/eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing/"
    "releases/download/v0.2.0-latent600/"
)

# relative directory, filename -> (bytes, sha256, urls)
DOWNLOADS = {
    ("", "generator.pt"): (
        58770103,
        "5c23ee044b2c8c87896ab06c7d2d350375463679e999bddbc62283e91fd58933",
        [RELEASE_BASE + "generator.pt"],
    ),
    ("", "detector.pt"): (
        34623725,
        "b7b3df1beb4e4c10fae2bd77fb78c9fba2ef814db57067ee04f9af728e7d96c9",
        [RELEASE_BASE + "detector.pt"],
    ),
    ("", "masknet.pt"): (
        70749,
        "58e35d1840029f306b6534134d75352f6c06b4765a3c167a2b4db72bc7867991",
        [RELEASE_BASE + "masknet.pt"],
    ),
    ("hf_facebook_audioseal", "generator_base.pth"): (
        58805980,
        "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748",
        [
            "https://hf-mirror.com/facebook/audioseal/resolve/main/generator_base.pth",
            "https://huggingface.co/facebook/audioseal/resolve/main/generator_base.pth",
        ],
    ),
    ("hf_facebook_audioseal", "detector_base.pth"): (
        34667641,
        "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9",
        [
            "https://hf-mirror.com/facebook/audioseal/resolve/main/detector_base.pth",
            "https://huggingface.co/facebook/audioseal/resolve/main/detector_base.pth",
        ],
    ),
}

# outputs of scripts/convert_base_checkpoints.py
CONVERTED = {
    "generator_base.restricted.pt": (
        58751848,
        "ad3ffcd495855b3f204b9aca17e4547c83ee85e6d591a0a70979492997aede66",
    ),
    "detector_base.restricted.pt": (
        34614683,
        "448045ea6024a1835998edba6065b0977b63cef15e8b23244410a5d44866d3de",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, size: int, sha: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == sha


ATTEMPTS = 3


def _stream(url: str, part: Path, size: int) -> None:
    offset = part.stat().st_size if part.is_file() else 0
    if offset > size:
        part.unlink()
        offset = 0
    if offset == size:
        return
    headers = {"User-Agent": "a045-weights-fetch/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        resumable = bool(offset) and getattr(response, "status", None) == 206
        written = offset if resumable else 0
        next_report = (written // (16 * 1024 * 1024) + 1) * 16 * 1024 * 1024
        with part.open("ab" if resumable else "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    print(f"       {written // (1024 * 1024)}/{size // (1024 * 1024)} MiB", flush=True)
                    next_report += 16 * 1024 * 1024
    if part.stat().st_size < size:
        raise OSError(f"连接提前结束：已下载 {part.stat().st_size:,} / {size:,} B")


def download(url: str, dest: Path, size: int, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            _stream(url, part, size)
            actual_size = part.stat().st_size
            actual_sha = sha256_file(part)
            if actual_size != size or actual_sha != sha:
                part.unlink(missing_ok=True)
                raise ValueError(
                    f"校验失败：{dest.name} 实际 {actual_size} B / {actual_sha}，期望 {size} B / {sha}"
                )
            part.replace(dest)
            return
        except Exception as exc:
            last_error = exc
            if attempt < ATTEMPTS:
                print(f"[retry] 第 {attempt} 次失败：{exc}；3 秒后重试", file=sys.stderr, flush=True)
                time.sleep(3)
    assert last_error is not None
    raise last_error


def fetch(label: str, dest: Path, size: int, sha: str, urls: list[str]) -> None:
    if verified(dest, size, sha):
        print(f"[skip] {label} 已存在且校验通过")
        return
    if dest.exists():
        print(f"[warn] {label} 已存在但大小或 SHA-256 不符，重新下载")
    errors = []
    for url in urls:
        print(f"[get ] {label} <- {url}", flush=True)
        try:
            download(url, dest, size, sha)
            print(f"[ok  ] {label} ({size:,} B)")
            return
        except Exception as exc:  # try the next mirror
            errors.append(f"{url}: {exc}")
            print(f"[fail] {exc}", file=sys.stderr, flush=True)
    raise SystemExit(f"下载失败：{label}\n" + "\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "weights", help="weight directory")
    args = parser.parse_args()
    out = args.output.expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out
    out = out.resolve()

    for module in ("torch", "omegaconf"):
        if importlib.util.find_spec(module) is None:
            raise SystemExit(
                f"缺少 Python 依赖 {module}。请先按 algorithms/a045/README.md 创建 .venv，"
                "并用 algorithms/a045/.venv/bin/python 运行本脚本。"
            )

    for (subdir, name), (size, sha, urls) in DOWNLOADS.items():
        dest = out / subdir / name if subdir else out / name
        label = str(dest.relative_to(out))
        fetch(label, dest, size, sha, urls)

    if all(verified(out / "converted" / name, size, sha) for name, (size, sha) in CONVERTED.items()):
        print("[skip] converted 权重已存在且校验通过")
    else:
        convert_script = ROOT / "scripts" / "convert_base_checkpoints.py"
        completed = subprocess.run(
            [
                sys.executable,
                str(convert_script),
                "--source",
                str(out / "hf_facebook_audioseal"),
                "--output",
                str(out / "converted"),
            ],
            cwd=str(ROOT),
        )
        if completed.returncode != 0:
            raise SystemExit(f"权重转换失败（退出码 {completed.returncode}）")

    for name, (size, sha) in CONVERTED.items():
        dest = out / "converted" / name
        if not verified(dest, size, sha):
            actual = f"{dest.stat().st_size} B / {sha256_file(dest)}" if dest.is_file() else "缺失"
            raise SystemExit(f"转换结果校验失败：{dest}（实际 {actual}，期望 {size} B / {sha}）")
        print(f"[ok  ] converted/{name} ({size:,} B)")

    print(f"\n全部 {len(DOWNLOADS) + len(CONVERTED)} 个权重文件已就绪并通过 SHA-256 校验：{out}")


if __name__ == "__main__":
    main()
