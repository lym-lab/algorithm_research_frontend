# -*- coding: utf-8 -*-
"""One-shot readiness check for the offline (local) demo.

    python demo_check.py

Runs two checks and prints one final verdict:

    [DEMO-READY]   线下演示可以开始
    [DEMO-BLOCKED] 有 FAIL 项，按提示处理后再演示

It starts and stops its own temporary server, so nothing is left running
afterwards.  Use ``start_demo.py`` / ``start_demo.bat`` afterwards for the
actual presentation.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(title: str, script: str, extra: tuple = ()) -> int:
    print(f"\n========== {title} ==========", flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(ROOT / script), *extra],
        cwd=str(ROOT), env=env,
    )
    return proc.returncode


def main() -> int:
    print("线下演示体检 —— 演示前跑一次，看到 [DEMO-READY] 就可以上台了", flush=True)
    rc_env = run("环境自检 check_env.py", "check_env.py")
    rc_web = run("Web 五链路 verify_web.py", "verify_web.py", ("--port", "8030"))

    print("\n========== 结论 ==========")
    if rc_env == 0 and rc_web == 0:
        print("[DEMO-READY] 本地演示可以开始")
        print("             启动：双击 start_demo.bat 或执行 python start_demo.py")
        print("             记住控制台打印的网址；8000 被占用时会自动改用 8001 等端口")
        return 0

    print("[DEMO-BLOCKED] 上方有 FAIL 项，处理后再演示")
    if rc_env != 0:
        print("  - 环境自检未通过：缺依赖时执行")
        print("      pip install -r requirements-min.txt    （Windows 无 MSVC 时用这份）")
        print("      pip install -r requirements.txt         （Ubuntu / 有 gcc 时用这份）")
    if rc_web != 0:
        print("  - Web 链路未通过：看 verify_web 的 FAIL 行，通常是端口占用或依赖缺失")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
