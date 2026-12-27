#!/usr/bin/env python3
"""Clone the three unmodified upstream baseline repositories at their locked commits.

Run from repository root or inside algorithms/group_a001_009_090_voice_privacy/:
    python algorithms/group_a001_009_090_voice_privacy/setup_third_party.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ALG_ROOT = Path(__file__).resolve().parent
TP = ALG_ROOT / "third_party"

REPOS = [
    ("E2E-VGuard", "https://github.com/wxzyd123/E2E-VGuard.git", None, "f303c1d", False),
    ("Enkidu", "https://github.com/NoobCodeNameless/Enkidu.git", None, "93c388e", False),
    ("speaker-anonymization", "https://github.com/DigitalPhonetics/speaker-anonymization.git", "codeswitching", "0e688e4", True),
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _merge_tree_preserve_existing(src_root: Path, dst_root: Path) -> None:
    """Merge cloned repository files into dst_root without clobbering pre-extracted weights."""
    for item in src_root.iterdir():
        dst_item = dst_root / item.name
        if item.name == ".git":
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.move(str(item), str(dst_item))
            continue
        if item.is_dir() and not item.is_symlink():
            if not dst_item.exists():
                shutil.move(str(item), str(dst_item))
            else:
                _merge_tree_preserve_existing(item, dst_item)
        else:
            if not dst_item.exists():
                dst_item.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(dst_item))


def clone_or_sync_repo(
    tp_dir: Path,
    name: str,
    url: str,
    branch: str | None,
    sha: str,
    recursive: bool,
) -> Path:
    """Clone upstream repo at locked commit, safely merging if weights were pre-extracted into dst."""
    tp_dir.mkdir(parents=True, exist_ok=True)
    dst = tp_dir / name
    git_marker = dst / ".git"

    if not dst.exists():
        cmd = ["git", "clone"]
        if branch:
            cmd += ["-b", branch]
        if recursive:
            cmd += ["--recursive"]
        cmd += [url, str(dst)]
        run(cmd)
        run(["git", "checkout", sha], cwd=dst)
        if recursive:
            run(["git", "submodule", "update", "--init", "--recursive"], cwd=dst)
        return dst

    if git_marker.exists():
        run(["git", "checkout", sha], cwd=dst)
        if recursive:
            run(["git", "submodule", "update", "--init", "--recursive"], cwd=dst)
        return dst

    # dst already exists without .git (e.g. user extracted offline weights into third_party/<name> first)
    print(f"[info] {dst} exists without .git (likely pre-extracted weights); cloning to temp dir and merging...")
    tmp_dst = tp_dir / f".{name}.clone_tmp"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    try:
        cmd = ["git", "clone"]
        if branch:
            cmd += ["-b", branch]
        if recursive:
            cmd += ["--recursive"]
        cmd += [url, str(tmp_dst)]
        run(cmd)
        run(["git", "checkout", sha], cwd=tmp_dst)
        if recursive:
            run(["git", "submodule", "update", "--init", "--recursive"], cwd=tmp_dst)
        _merge_tree_preserve_existing(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst, ignore_errors=True)
    return dst


def ensure_checkpoints_link(alg_root: Path | None = None) -> None:
    """Ensure third_party/E2E-VGuard/checkpoints links to checkpoints/ (required by upstream A001)."""
    root = alg_root or ALG_ROOT
    upstream_dir = root / "third_party" / "E2E-VGuard"
    if not upstream_dir.is_dir():
        return
    src = root / "checkpoints"
    src.mkdir(parents=True, exist_ok=True)
    target = upstream_dir / "checkpoints"
    if target.is_symlink():
        if target.exists():
            return
        target.unlink()
    elif target.exists():
        return
    if os.name == "nt":
        run(["cmd", "/c", "mklink", "/J", str(target), str(src)])
    else:
        os.symlink(os.path.join("..", "..", "checkpoints"), target)


def main() -> None:
    TP.mkdir(parents=True, exist_ok=True)
    for name, url, branch, sha, recursive in REPOS:
        clone_or_sync_repo(TP, name, url, branch, sha, recursive)
    ensure_checkpoints_link(ALG_ROOT)
    print("\nAll three upstream repositories are ready under:", TP)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
