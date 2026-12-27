# -*- coding: utf-8 -*-
"""Environment self-check for the live demo.

    python check_env.py

Exit code 0 means the project can be demonstrated as-is; 1 means something
must be fixed first.  The check is deliberately chatty: on the day of the
acceptance demo it is more useful to see *what* is missing than to get a
single pass/fail bit.
"""

from __future__ import annotations

import importlib
import os
import socket
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

REQUIRED = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("soundfile", "soundfile"),
    ("pywt", "PyWavelets"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
]

OPTIONAL = [
    ("matplotlib", "matplotlib（出图，缺失时跳过绘图）"),
    ("lameenc", "lameenc（MP3 攻击编码，缺失时回退到 ffmpeg）"),
    ("pesq", "pesq（PESQ 指标，缺失时页面显示 —）"),
    ("torch", "torch（判决层，缺失时只用阈值判决）"),
]

REQUIRED_FILES = [
    "app/server.py",
    "app/static/index.html",
    "src/wm/watermark.py",
    "src/wm/features.py",
    "src/wm/dtcwt.py",
    "src/wm/attacks.py",
    "src/wm/metrics.py",
    "src/wm/baseline_dwt.py",
    "src/wm/sample.py",
    "scripts/run_experiments.py",
    "scripts/run_case_study.py",
    "scripts/run_baseline_compare.py",
    "requirements.txt",
    "README.md",
]

OPTIONAL_FILES = [
    "models/detector.pt",
    "data/thchs30/manifest.txt",
]

DEMO_OUTPUTS = [
    "results/ber_common_attacks.csv",
    "results/ber_desync_attacks.csv",
    "results/snr_pesq_grid.csv",
    "results/case_study.csv",
    "results/baseline_compare_summary.csv",
    "results/figures/ber_common_attacks.png",
    "results/figures/case_study.png",
    "results/figures/baseline_compare.png",
]


def check_packages() -> list:
    missing = []
    print("[1/5] Python 依赖")
    print(f"      解释器：{sys.executable}")
    print(f"      版本：{sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        print("      [FAIL] 需要 Python 3.9 及以上")
        missing.append("python")
    for mod, pkg in REQUIRED:
        try:
            importlib.import_module(mod)
            print(f"      [OK]   {pkg}")
        except Exception as exc:  # noqa: BLE001
            print(f"      [MISS] {pkg} -> {exc}")
            missing.append(pkg)
    for mod, pkg in OPTIONAL:
        try:
            importlib.import_module(mod)
            print(f"      [OK]   {pkg}")
        except Exception:  # noqa: BLE001
            print(f"      [SKIP] {pkg}")
    return missing


def check_files() -> list:
    print("[2/5] 关键文件")
    missing = []
    for rel in REQUIRED_FILES:
        ok = (BASE / rel).exists()
        print(f"      [{'OK' if ok else 'MISS'}]   {rel}")
        if not ok:
            missing.append(rel)
    for rel in OPTIONAL_FILES:
        ok = (BASE / rel).exists()
        print(f"      [{'OK' if ok else 'SKIP'}]   {rel}（可选）")
    return missing


def check_outputs() -> list:
    print("[3/5] 演示产物（离线兜底用）")
    missing = []
    for rel in DEMO_OUTPUTS:
        ok = (BASE / rel).exists()
        print(f"      [{'OK' if ok else 'MISS'}]   {rel}")
        if not ok:
            missing.append(rel)
    return missing


def check_port(port: int = 8000) -> bool:
    print(f"[4/5] 端口 {port}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        busy = s.connect_ex(("127.0.0.1", port)) == 0
    if busy:
        print(f"      [WARN] 端口 {port} 已被占用（可能已有实例在运行，start_demo.py 会自动换端口）")
    else:
        print("      [OK]   端口空闲")
    return busy


def main() -> int:
    missing_pkgs = check_packages()
    missing_files = check_files()
    missing_outs = check_outputs()
    check_port()
    print("[5/5] 结论")
    if missing_pkgs:
        print("      [FAIL] 依赖缺失，先执行：python -m pip install -r requirements.txt")
    if missing_files:
        print("      [FAIL] 项目文件不完整，请确认在项目根目录执行")
    if missing_outs:
        print("      [WARN] 产物缺失，可执行：python scripts/run_experiments.py 等脚本重新生成")
    if not missing_pkgs and not missing_files:
        print("      [READY] 可以直接演示：python start_demo.py 或双击 start_demo.bat")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
