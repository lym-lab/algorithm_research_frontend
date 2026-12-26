#!/usr/bin/env python3
"""Clone the three unmodified upstream baseline repositories at their locked commits.

Run from repository root or inside algorithms/group_a001_009_090_voice_privacy/:
    python algorithms/group_a001_009_090_voice_privacy/setup_third_party.py
"""
from __future__ import annotations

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


def main() -> None:
    TP.mkdir(parents=True, exist_ok=True)
    for name, url, branch, sha, recursive in REPOS:
        dst = TP / name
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
    print("\nAll three upstream repositories are ready under:", TP)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
