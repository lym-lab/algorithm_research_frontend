"""Download the released SecureSpectra LibriSpeech checkpoints.

The checkpoints are not committed to the course repository because of their
size. They are downloaded from the official UTAustin-SwarmLab/SecureSpectra
repository and verified against SHA-256 checksums.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "SecureSpectra-main" / "libri_experiments"
RAW_BASE = "https://raw.githubusercontent.com/UTAustin-SwarmLab/SecureSpectra/main/libri_experiments"
JSDELIVR_BASE = "https://cdn.jsdelivr.net/gh/UTAustin-SwarmLab/SecureSpectra@main/libri_experiments"
API_BASE = "https://api.github.com/repos/UTAustin-SwarmLab/SecureSpectra/contents/libri_experiments"

# Official files at commit c44b34d3bf2e9e41bd44789114f42694c9551b09
WEIGHTS = {
    "best_model_sign_libri.pt": ("d41f844cb4da4e99d498e5b80e636c05494ae716188798e0f43499bd4eea2a6e", 1922346),
    "best_model_verify_libri.pt": ("c8e1ec3f15ed53da38894e3c0e07689f960f9f2b5d7ca9df9d206823ca93dd47", 1598418),
}


def source_urls(filename: str) -> list[str]:
    return [
        f"{RAW_BASE}/{filename}",
        f"{JSDELIVR_BASE}/{filename}",
        f"{API_BASE}/{filename}?ref=main",
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ssl_context() -> ssl.SSLContext:
    """Use certifi's CA bundle when the Python install lacks system roots."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, part: Path, github_api: bool = False) -> None:
    headers = {"Accept": "application/vnd.github.raw"} if github_api else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, context=ssl_context(), timeout=60) as response, part.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)


def fetch_with_curl(url: str, part: Path, github_api: bool = False) -> None:
    command = [
        "curl", "-4", "-fL", "--connect-timeout", "15", "--max-time", "600",
        "--retry", "3", "-o", str(part),
    ]
    if github_api:
        command += ["-H", "Accept: application/vnd.github.raw"]
    subprocess.run(command + [url], check=True)


def download(filename: str, destination: Path, force: bool = False) -> None:
    expected, size = WEIGHTS[filename]
    if destination.exists() and not force:
        if sha256(destination) == expected:
            print(f"已存在且校验通过: {destination}")
            return
        print(f"现有文件校验失败，将重新下载: {destination}", file=sys.stderr)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    urls = source_urls(filename)
    errors = []
    for url in urls:
        part.unlink(missing_ok=True)
        github_api = url.startswith(API_BASE)
        print(f"下载 {url}")
        try:
            try:
                fetch(url, part, github_api=github_api)
            except (OSError, urllib.error.URLError) as exc:
                # Some Python installs have broken proxy/TLS settings; curl is
                # already available on the target Linux image.
                if shutil.which("curl") is None:
                    raise
                print(f"urllib 下载失败（{exc}），改用 curl", file=sys.stderr)
                fetch_with_curl(url, part, github_api=github_api)
            actual = sha256(part)
            if actual != expected or part.stat().st_size != size:
                raise ValueError(f"校验失败: 期望 {expected}/{size}，实际 {actual}/{part.stat().st_size}")
            part.replace(destination)
            if not (destination.exists() and sha256(destination) == expected and destination.stat().st_size == size):
                destination.unlink(missing_ok=True)
                raise ValueError("落盘后校验失败")
            print(f"已保存并校验: {destination}")
            return
        except Exception as exc:  # noqa: BLE001 - try the next official mirror
            errors.append(f"{url}: {exc}")
            print(f"该地址下载失败，尝试下一个地址: {exc}", file=sys.stderr)
    part.unlink(missing_ok=True)
    raise SystemExit("所有下载地址均失败:\n" + "\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="重新下载并覆盖已有权重")
    args = parser.parse_args()
    for filename in WEIGHTS:
        download(filename, REPO / filename, force=args.force)


if __name__ == "__main__":
    main()
