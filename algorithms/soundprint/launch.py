"""Windows x64 classroom launcher. Reuse local files after a successful setup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import time
import urllib.request
import webbrowser
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV = ROOT / ".venv"
PY = ENV / "Scripts/python.exe"
RUNTIME = HERE / "runtime"
PACKS = {
    "N009-win64-py312-wheels.zip": "57c7f1db4865d4e8400a162a1cf387dff820ba302cb2e7cae99f46e0d1c1f3c3",
    "Soundprint-runtime-v1.zip": "941ee0f2768a72bfcb46ebb2fee8d55f1493f4e1fdb6c75c31dd0c5ba86aa103",
}

def run(*args):
    sp.run(args, check=True)

def install(downloads):
    archives = {}
    for name, digest in PACKS.items():
        file = next((d / name for d in (downloads, ROOT) if (d / name).is_file()), None)
        if not file:
            raise RuntimeError(f"缺少 {name}，请将原始 ZIP 放到 {downloads} 或项目根目录")
        print("校验", file, flush=True)
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(f"{name} 校验失败，请核对下载是否完整")
        archives[name] = file
    if not PY.exists():
        run(sys.executable, "-m", "venv", ENV)
    with zipfile.ZipFile(archives["N009-win64-py312-wheels.zip"]) as archive:
        archive.extractall(ENV)
    run(PY, "-m", "pip", "install", "--no-compile", "--no-index", "--find-links",
        ENV/"wheels", "--require-hashes", "-r", ENV/"wheels/locked.txt")
    if not RUNTIME.exists():
        with zipfile.ZipFile(archives["Soundprint-runtime-v1.zip"]) as archive:
            archive.extractall(HERE)
    run("npm.cmd", "install", "--no-audit", "--no-fund", "--package-lock=false")

def check():
    if not PY.exists() or not (ROOT/"node_modules/.bin/vite.cmd").exists():
        raise RuntimeError("依赖未就绪，请先运行 setup.cmd")
    run(PY, "-m", "pip", "check")
    root = RUNTIME / "outputs/local-demo"
    if not (root/"web/index.html").is_file():
        raise RuntimeError("运行包目录不完整，请按 README 检查 runtime，已有文件不会被覆盖")
    import csv
    with (ROOT/"docs/soundprint/weights.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    if len(rows) != 12:
        raise RuntimeError("模型清单异常")
    for row in rows:
        with (root/row[3]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row[4]:
                raise RuntimeError("权重校验失败 " + row[3])
    print("12 组权重校验通过", flush=True)

def wait_for(url, process, backend=False):
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError("进程提前退出，请查看上方日志")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if not backend or json.load(response).get("model") == "soundprint-v2":
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("等待服务启动超时，请检查上方日志")

def start(smoke=False):
    for port in (18768, 5173):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"端口 {port} 已占用，请先关闭旧服务或按 README 分别启动")
    processes = []
    try:
        processes.append(sp.Popen([PY, "-B", "-u", HERE/"serve.py"]))
        wait_for("http://127.0.0.1:18768/api/status", processes[0], True)
        processes.append(sp.Popen(["node", "node_modules/vite/bin/vite.js", "--host",
                                  "127.0.0.1", "--port", "5173", "--strictPort", "--configLoader", "native"]))
        url = "http://127.0.0.1:5173/"
        wait_for(url, processes[1])
        print("按 Ctrl+C 退出两个服务", url+"#/methods/soundprint", flush=True)
        if smoke:
            run(PY, "-B", HERE/"smoke.py")
            return
        webbrowser.open(url+"#/methods/soundprint")
        while all(p.poll() is None for p in processes):
            time.sleep(1)
    finally:
        for p in reversed(processes):
            if p.poll() is None:
                p.terminate()
            p.wait()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["setup", "check", "start", "smoke"])
    parser.add_argument("--downloads", type=Path, default=Path.home()/"Downloads")
    args = parser.parse_args()
    os.chdir(ROOT)
    for key in ("SOUNDPRINT_HOME", "PYTHONPATH"):
        os.environ.pop(key, None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    try:
        if sys.version_info[:2] != (3,12) or sys.maxsize <= 2**32:
            raise RuntimeError("需要 Python 3.12 x64")
        if not shutil.which("npm.cmd") or not shutil.which("node"):
            raise RuntimeError("请安装 Node.js 24 LTS 后重新打开")
        if int(sp.check_output(["node","-p","process.versions.node.split('.')[0]"])) < 22:
            raise RuntimeError("需要 Node.js 22 或更新版本")
        if args.mode == "setup":
            install(args.downloads)
        check()
        if args.mode in ("start", "smoke"):
            start(args.mode == "smoke")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        sys.exit(f"未完成。{exc}")
