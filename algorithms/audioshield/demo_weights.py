"""Install the pinned demo weights from this fork's public GitHub Release."""
import hashlib
from http.client import HTTPException
import logging
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from inference import HASHES, ROOT

URL = ("https://github.com/zlflly/algorithm_research_frontend/releases/download/"
       "audioshield-weights-v1/AudioShield-demo-weights.zip")
ASSET_API = ("https://api.github.com/repos/zlflly/algorithm_research_frontend/"
             "releases/assets/916385558")
SHA256 = "e6181ecb1b8a75d30ae2621c23401ff71e05e02e9ac488efcef48ec937f429a8"
SIZE = 159469377
LOG = logging.getLogger("uvicorn.error")


def download(target, url):
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(url, headers={"Accept": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=20) as response, target.open("wb") as out:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            size += len(chunk)
            if size > SIZE:
                raise ValueError("权重包超过预期大小。")
            digest.update(chunk)
            out.write(chunk)
            if size % (32 * 1024 * 1024) == 0:
                LOG.info("已下载 %d MiB", size // 1024 // 1024)
    if size != SIZE or digest.hexdigest() != SHA256:
        raise ValueError("演示权重包不完整或 SHA-256 校验失败。")


def install_missing(directory):
    missing = [name for name in HASHES if not (directory / name).is_file()]
    if not missing:
        return
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        archive = Path(tmp) / "demo.zip"
        LOG.info("首次启动，正在下载 AudioShield 演示权重（约 152 MiB）…")
        try:
            download(archive, URL)
        except (OSError, HTTPException, ValueError):
            LOG.warning("直接下载失败，正在通过 GitHub API 重试…")
            download(archive, ASSET_API)
        with zipfile.ZipFile(archive) as bundle:
            for name in missing:
                staged = Path(tmp) / Path(name).name
                digest = hashlib.sha256()
                with bundle.open("weights/" + name) as src, staged.open("wb") as out:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        digest.update(chunk)
                        out.write(chunk)
                if digest.hexdigest() != HASHES[name]:
                    raise ValueError(f"{name} 校验失败。")
            for name in missing:
                dest = directory / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    (Path(tmp) / dest.name).replace(dest)
    LOG.info("AudioShield 演示权重安装完成。")


def weights_directory():
    # Explicit directories are managed by the operator and may be read-only.
    if os.environ.get("AUDIOSHIELD_WEIGHTS"):
        return Path(os.environ["AUDIOSHIELD_WEIGHTS"])
    directory = ROOT / "weights"
    try:
        install_missing(directory)
    except (OSError, HTTPException, ValueError, zipfile.BadZipFile, KeyError) as exc:
        raise RuntimeError(
            f"自动安装权重失败，请检查网络和磁盘空间，或手动下载 {URL} "
            f"并解压到 {ROOT} 后重新启动。"
        ) from exc
    return directory
