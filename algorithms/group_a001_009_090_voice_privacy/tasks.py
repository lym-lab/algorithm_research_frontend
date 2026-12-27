"""唯一命令入口（Windows 无 make 时用它；Makefile 只是薄封装）。

    python tasks.py setup            # 装依赖 + 建 junction + 拉上游仓库 + 拉权重
    python tasks.py upstream         # 只拉三个官方仓库（pin 到固定 commit）
    python tasks.py pull-weights     # 只拉权重并校验 sha256
    python tasks.py demo             # 单条冒烟：保护 -> 指标
    python tasks.py eval EXP=paper_table LIMIT=3
    python tasks.py matrix           # 信道矩阵（加分项 L2）
    python tasks.py serve            # 起 FastAPI + 前端
    python tasks.py test             # 单测
    python tasks.py parity           # 与冻结基线比容差
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
# 解释器：优先 E2E_PYTHON；Windows 用嵌入式 .py310；Linux 用 .venv（服务器上就是 /opt/e2e-venv）
_DEFAULT_PY = (
    os.path.join(ROOT, ".py310", "python.exe") if os.name == "nt"
    else os.path.join(ROOT, ".venv", "bin", "python")
)
PY = os.environ.get("E2E_PYTHON") or _DEFAULT_PY
# 代理只在环境变量显式给出时使用：以前硬编码 127.0.0.1:7890，没有本地代理的机器
# （助教机器、云主机）pip/git 会直接失败。
PROXY = os.environ.get("E2E_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""


def _pip_proxy() -> list[str]:
    return ["--proxy", PROXY] if PROXY else []

UPSTREAMS = [
    # (名字, URL, 分支, commit)
    ("E2E-VGuard", "https://github.com/wxzyd123/E2E-VGuard.git", "main",
     "f303c1d74d0a0309e397b720baf3b22458d97268"),
    ("Enkidu", "https://github.com/NoobCodeNameless/Enkidu.git", "main",
     "93c388e4ec5adfa66eabb230c4d8790d300f23a9"),
    ("speaker-anonymization", "https://github.com/DigitalPhonetics/speaker-anonymization.git", "codeswitching",
     "0e688e400b5bebb74c0beaeaf257eb58f0ebe25c"),
]


def run(cmd: list[str], **kw) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT, **kw)


def ensure_python() -> str:
    if not os.path.exists(PY):
        if os.name == "nt":
            print(
                "缺少 .py310（Python 3.10 嵌入式发行版）。\n"
                "  1) python tools/fetch.py https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip tools/bin/py310-embed.zip\n"
                "  2) 解压到 .py310/，把 python310._pth 改成: python310.zip / . / Lib\\site-packages / .. / import site\n"
                "  3) python tools/fetch.py <pip wheel> tools/bin/pip.whl 后解压进 .py310/Lib/site-packages\n"
            )
        else:
            print(
                f"缺少虚拟环境：{PY}\n"
                "  在 Linux 服务器上：bash deploy/server_setup.sh（会建 /opt/e2e-venv 并装依赖）\n"
                "  或手动：python3 -m venv .venv && .venv/bin/pip install -r requirements/lock.txt\n"
                "  也可以设 E2E_PYTHON=/opt/e2e-venv/bin/python 指定解释器\n"
            )
        sys.exit(2)
    return PY


def _git_flags() -> list:
    """git 的 SSL 后端与代理在不同平台上不一样：Windows 需要 openssl+代理，
    Linux 只有 gnutls 且云主机通常直连。写错会得到 `Unsupported SSL backend 'openssl'`。"""
    flags = []
    if os.name == "nt":
        flags += ["-c", "http.sslBackend=openssl",
                  "-c", f"http.proxy={PROXY}", "-c", f"https.proxy={PROXY}"]
    elif os.environ.get("E2E_PROXY"):
        flags += ["-c", f"http.proxy={os.environ['E2E_PROXY']}",
                  "-c", f"https.proxy={os.environ['E2E_PROXY']}"]
    return flags


def cmd_upstream(_args) -> int:
    """拉取三个官方实现到 third_party/ 并 pin 到固定 commit（都不进本仓库）。"""
    git = ["git"] + _git_flags()
    rc = 0
    for name, url, branch, commit in UPSTREAMS:
        dst = os.path.join(ROOT, "third_party", name)
        if os.path.isdir(os.path.join(dst, ".git")):
            print(f"upstream exists: {name}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        rc = run(git + ["clone", "--depth", "1", "-b", branch,
                        "--no-recurse-submodules", url, dst])
        if rc != 0:
            print(f"[warn] {name} clone failed (rc={rc})，跳过")
            continue
        if run(git + ["-C", dst, "cat-file", "-e", commit]) == 0:
            run(git + ["-C", dst, "checkout", commit])
        try:
            sha = subprocess.check_output(
                ["git", "-C", dst, "rev-parse", "--short", "HEAD"]).decode().strip()
        except Exception:  # noqa: BLE001
            sha = "?"
        print(f"[info] {name} @ {sha}")
    return rc


def cmd_setup(args) -> int:
    py = ensure_python()
    # 优先用锁文件（可复现）；lock.txt 里 torch 三件套走 PyTorch 官方 wheel index
    lock = os.path.join(ROOT, "requirements", "lock.txt")
    if os.path.exists(lock):
        rc = run([py, "-m", "pip", "install", "-r", lock, *_pip_proxy()])
    else:
        rc = run([py, "-m", "pip", "install", "-r", os.path.join(ROOT, "requirements", "core.txt"), *_pip_proxy()])
        rc = rc or run([py, "-m", "pip", "install", "-r",
                        os.path.join(ROOT, "requirements", "torch_cu121.txt"),
                        "--index-url", "https://download.pytorch.org/whl/cu121", *_pip_proxy()])
    if rc != 0:
        print(f"[error] pip install 失败（rc={rc}），setup 中止")
        return rc
    run([py, "-c", "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"])
    cmd_upstream(args)
    cmd_link(args)
    return cmd_pull_weights(args)


def cmd_link(_args) -> int:
    """在 third_party/E2E-VGuard 下建 checkpoints 链接（上游用相对路径读权重）。

    POSIX 用**相对**符号链接（../../checkpoints）：宿主机和容器里的路径布局不同，
    绝对链接搬进容器就断了。
    """
    target = os.path.join(ROOT, "third_party", "E2E-VGuard", "checkpoints")
    src = os.path.join(ROOT, "checkpoints")
    os.makedirs(src, exist_ok=True)
    if os.path.islink(target):
        if os.path.exists(target):
            print(f"link exists: {target}")
            return 0
        os.unlink(target)  # 断链（比如从另一台机器拷过来的绝对链接）
    if os.path.exists(target):
        print(f"junction exists: {target}")
        return 0
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.name == "nt":
        return run(["cmd", "/c", "mklink", "/J", target, src])
    return run(["ln", "-s", os.path.join("..", "..", "checkpoints"), target])


def cmd_pull_weights(_args) -> int:
    ensure_python()
    rc = run([PY, "tools/download_weights.py"])
    if rc != 0:
        return rc
    vits = os.path.join(ROOT, "checkpoints", "VITS", "pretrained_ljs.pth")
    if not os.path.exists(vits):
        os.makedirs(os.path.dirname(vits), exist_ok=True)
        rc = run([PY, "tools/fetch.py",
                  "https://drive.usercontent.google.com/download?id=1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT&export=download&confirm=t",
                  vits])
        if rc != 0:
            return rc
    run([PY, "tools/patch_styletts2_config.py"])
    return run([PY, "tools/check_weights.py"])


def cmd_demo(args) -> int:
    ensure_python()
    return run([PY, "tools/demo.py", *args.rest])


def cmd_eval(args) -> int:
    ensure_python()
    argv = [PY, "tools/evaluate.py", "--exp", args.exp, "--manifest", args.manifest]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.device:
        argv += ["--device", args.device]
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    if args.chunk is not None:
        argv += ["--chunk", str(args.chunk)]
    if args.tag:
        argv += ["--tag", args.tag]
    return run(argv)


def cmd_eval_a009(args) -> int:
    ensure_python()
    argv = [PY, "tools/evaluate_a009.py", "--manifest", args.manifest,
            "--train", str(args.train or 20), "--test", str(args.limit or 4)]
    if args.steps:
        argv += ["--steps", str(args.steps)]
    if args.device:
        argv += ["--device", args.device]
    if args.tag:
        argv += ["--tag", args.tag]
    return run(argv)


def cmd_matrix(args) -> int:
    ensure_python()
    return run([PY, "tools/evaluate.py", "--exp", "matrix", "--manifest", args.manifest,
                "--limit", str(args.limit or 3),
                "--chunk", str(args.chunk if args.chunk is not None else 0),
                "--tag", args.tag or "bonus"])


def cmd_ablation(args) -> int:
    ensure_python()
    return run([PY, "tools/evaluate.py", "--exp", "ablation", "--manifest", args.manifest,
                "--limit", str(args.limit or 2)])


def cmd_serve(args) -> int:
    ensure_python()
    return run([PY, "-m", "uvicorn", "app.backend.main:app", "--host", args.host,
                "--port", str(args.port)])


def cmd_test(_args) -> int:
    ensure_python()
    return run([PY, "-m", "pytest", "-q", "tests"])


def cmd_parity(args) -> int:
    ensure_python()
    return run([PY, "tools/parity_check.py",
                "--baseline", args.baseline or "results/baseline/a001.json"])


def cmd_freeze(args) -> int:
    ensure_python()
    return run([PY, "tools/freeze_baseline.py", "--run", args.run,
                "--out", args.out or "results/baseline/a001.json"])


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    targets = [
        ("setup", cmd_setup), ("upstream", cmd_upstream), ("link", cmd_link),
        ("pull-weights", cmd_pull_weights), ("demo", cmd_demo), ("eval", cmd_eval),
        ("eval-a009", cmd_eval_a009), ("matrix", cmd_matrix), ("ablation", cmd_ablation),
        ("serve", cmd_serve), ("test", cmd_test), ("parity", cmd_parity), ("freeze", cmd_freeze),
    ]
    for name, fn in targets:
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("rest", nargs="*")
        p.add_argument("--exp", default="paper_table")
        p.add_argument("--manifest", default="libritts_subset")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--device", default="")
        p.add_argument("--epochs", type=int, default=0)
        p.add_argument("--steps", type=int, default=0)
        p.add_argument("--train", type=int, default=0)
        p.add_argument("--chunk", type=float, default=None)
        p.add_argument("--tag", default="")
        p.add_argument("--host", default="0.0.0.0")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--baseline", default="")
        p.add_argument("--run", default="")
        p.add_argument("--out", default="")

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
