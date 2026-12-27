#!/usr/bin/env python3
"""One-click cross-platform bootstrapper and full-stack launcher for Group A001-009-090.

Run from the repository root:
    python algorithms/group_a001_009_090_voice_privacy/run_all.py

What this script automates (excluding manual download of Baidu Netdisk offline weights):
1. Clones the three unmodified upstream repositories into third_party/ and links checkpoints/.
2. Creates a Python 3.10 virtual environment (.venv) and installs PyTorch + pinned dependencies.
3. Auto-patches StyleTTS2 relative config paths when offline weights are present.
4. Installs frontend Node.js dependencies (npm install) when node_modules/ is absent.
5. Starts both the FastAPI backend (127.0.0.1:8000) and Vite frontend (127.0.0.1:5173) together.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ALG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ALG_ROOT.parent.parent
VENV_DIR = ALG_ROOT / ".venv"
SETUP_MARKER = VENV_DIR / ".setup_done.json"
TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

KEY_WEIGHT_DIRS = (
    ("A009 Enkidu / Enkidu-Plus UFP", ALG_ROOT / "checkpoints" / "a009"),
    ("ECAPA 声纹评测模型", ALG_ROOT / "checkpoints" / "ecapa"),
    ("A001 E2E-VGuard 权重", ALG_ROOT / "checkpoints" / "VITS"),
    ("A090 GANmulti / Toucan 权重", ALG_ROOT / "checkpoints" / "a090"),
)


def _info(msg: str) -> None:
    print(f"[run_all] {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"[run_all][warn] {msg}", flush=True)


def _error(msg: str) -> None:
    print(f"[run_all][error] {msg}", file=sys.stderr, flush=True)


def _venv_python(venv_dir: Path = VENV_DIR) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _probe_python_version(exe: str | Path) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [str(exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        major, minor = out.split(".")[:2]
        return int(major), int(minor)
    except Exception:
        return None


def _detect_cuda_gpu() -> bool:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return False
    try:
        res = subprocess.run(
            [nvsmi, "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def _resolve_device(requested: str) -> str:
    if requested in ("cpu", "cuda"):
        return requested
    return "cuda" if _detect_cuda_gpu() else "cpu"


def _find_python310(explicit: str | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_py = os.environ.get("E2E_PYTHON")
    if env_py:
        candidates.append(Path(env_py))

    for local_py in (_venv_python(VENV_DIR), ALG_ROOT / ".py310" / "python.exe"):
        if local_py.is_file():
            candidates.append(local_py)

    if sys.version_info[:2] == (3, 10):
        candidates.append(Path(sys.executable))

    if os.name == "nt":
        py_launcher = shutil.which("py")
        if py_launcher:
            try:
                out = subprocess.check_output(
                    [py_launcher, "-3.10", "-c", "import sys; print(sys.executable)"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=10,
                ).strip()
                if out:
                    candidates.append(Path(out))
            except Exception:
                pass
        for name in ("python3.10.exe", "python3.10"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
    else:
        for name in ("python3.10", "python3"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower() if os.name == "nt" else str(cand)
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        ver = _probe_python_version(cand)
        if ver == (3, 10):
            return cand
        if explicit and Path(explicit) == cand:
            _warn(f"指定的 Python ({cand}) 版本为 {ver}，并非推荐的 3.10，将继续尝试使用。")
            return cand
    return None


def _run_checked(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    _info("+ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _deps_fingerprint(device: str) -> str:
    h = hashlib.sha256()
    h.update(device.encode("utf-8"))
    for rel in (
        "requirements.txt",
        "requirements/torch_cpu.txt",
        "requirements/torch_cu121.txt",
    ):
        p = ALG_ROOT / rel
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _venv_ready(py_exe: Path, expected_fp: str) -> bool:
    if not py_exe.is_file() or not SETUP_MARKER.is_file():
        return False
    try:
        meta = json.loads(SETUP_MARKER.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != expected_fp:
            return False
    except Exception:
        return False
    res = subprocess.run(
        [str(py_exe), "-c", "import fastapi, uvicorn, torch, transformers, speechbrain, whisper"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def _third_party_ready() -> bool:
    expected = (
        ALG_ROOT / "third_party" / "E2E-VGuard" / "E2E_VGuard.py",
        ALG_ROOT / "third_party" / "Enkidu" / "core" / "enkidu.py",
        ALG_ROOT
        / "third_party"
        / "speaker-anonymization"
        / "anonymization"
        / "modules"
        / "tts"
        / "IMSToucan"
        / "Preprocessing"
        / "TextFrontend.py",
    )
    return all(p.is_file() for p in expected)


def ensure_third_party() -> None:
    if not _third_party_ready():
        if not shutil.which("git"):
            raise RuntimeError("未检测到 git，请先安装 Git 后重试。")
        _info("拉取三篇论文官方上游源码到 third_party/ ...")
        _run_checked([sys.executable, str(ALG_ROOT / "setup_third_party.py")], cwd=REPO_ROOT)
    else:
        _info("third_party/ 上游源码已就位，跳过克隆。")

    sys.path.insert(0, str(ALG_ROOT))
    from setup_third_party import ensure_checkpoints_link

    ensure_checkpoints_link(ALG_ROOT)


def ensure_backend_venv(device: str, explicit_py: str | None, mirror: bool, reinstall: bool) -> Path:
    base_py = _find_python310(explicit_py)
    if base_py is None:
        _error("未找到 Python 3.10（当前脚本运行在 Python %s）。" % sys.version.split()[0])
        _error("本项目的 torch 2.3.0 / numpy 1.23.5 / numba 0.56.4 需要 Python 3.10。")
        if os.name == "nt":
            _error("Windows 安装建议：winget install Python.Python.3.10  （或用 --python 指定已有 python.exe 路径）")
        else:
            _error("Ubuntu/Debian 安装建议：sudo apt update && sudo apt install -y python3.10 python3.10-venv ffmpeg libsndfile1 espeak-ng")
        sys.exit(2)

    if base_py.resolve() == _venv_python(VENV_DIR).resolve():
        py_exe = base_py
    elif base_py.parent.name == ".py310":
        py_exe = base_py
    else:
        py_exe = _venv_python(VENV_DIR)
        if not py_exe.is_file():
            _info(f"使用 {base_py} 创建 Python 3.10 虚拟环境: {VENV_DIR}")
            _run_checked([str(base_py), "-m", "venv", str(VENV_DIR)], cwd=ALG_ROOT)

    fp = _deps_fingerprint(device)
    if not reinstall and _venv_ready(py_exe, fp):
        _info(f"后端 Python 依赖已就绪 ({py_exe})，跳过 pip 安装。")
        return py_exe

    pip_common = ["-i", TSINGHUA_PYPI] if mirror else []
    torch_req = "requirements/torch_cu121.txt" if device == "cuda" else "requirements/torch_cpu.txt"
    torch_url = "https://download.pytorch.org/whl/cu121" if device == "cuda" else "https://download.pytorch.org/whl/cpu"

    _info(f"开始安装后端依赖（设备模式: {device}）...")
    _run_checked([str(py_exe), "-m", "pip", "install", "--upgrade", "pip", *pip_common], cwd=ALG_ROOT)
    _run_checked(
        [str(py_exe), "-m", "pip", "install", "-r", torch_req, "--extra-index-url", torch_url, *pip_common],
        cwd=ALG_ROOT,
    )
    _run_checked([str(py_exe), "-m", "pip", "install", "setuptools==75.6.0", *pip_common], cwd=ALG_ROOT)
    _run_checked([str(py_exe), "-m", "pip", "install", "-r", "requirements.txt", *pip_common], cwd=ALG_ROOT)
    _run_checked(
        [str(py_exe), "-m", "pip", "install", "--no-build-isolation", "openai-whisper==20231117", *pip_common],
        cwd=ALG_ROOT,
    )
    _run_checked(
        [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
            "numpy==1.23.5",
            "huggingface_hub==0.25.2",
            "transformers==4.44.2",
            *pip_common,
        ],
        cwd=ALG_ROOT,
    )

    if py_exe.resolve() == _venv_python(VENV_DIR).resolve():
        SETUP_MARKER.write_text(
            json.dumps({"device": device, "fingerprint": fp, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
            encoding="utf-8",
        )
    return py_exe


def check_weights_and_patch(py_exe: Path | None) -> bool:
    missing = [label for label, path in KEY_WEIGHT_DIRS if not path.is_dir() or not any(path.iterdir())]
    styletts_cfg = ALG_ROOT / "checkpoints" / "StyleTTS2" / "base_models" / "config.yml"
    if styletts_cfg.is_file() and py_exe is not None:
        _info("检测到 StyleTTS2 config.yml，自动校验并修正相对路径...")
        subprocess.run([str(py_exe), str(ALG_ROOT / "tools" / "patch_styletts2_config.py")], cwd=str(ALG_ROOT), check=False)

    if missing:
        _warn("尚未检测到完整的离线模型权重目录（缺少: " + "、".join(missing) + "）。")
        _warn("请从 README 第 2 节百度网盘下载离线权重包（提取码 xsnq）并解压合并至：")
        _warn(f"  {ALG_ROOT}")
        _warn("未放置权重时：前端页面与第 7 节 5 组预置样例仍可正常浏览和试听，但实时算法推理会返回 503。")
        return False
    _info("关键离线权重目录已检测到。")
    return True


def _npm_exe() -> str:
    exe = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
    if not exe:
        raise RuntimeError("未检测到 npm，请先安装 Node.js >= 22（https://nodejs.org/）。")
    return exe


def ensure_frontend_deps() -> str:
    npm = _npm_exe()
    if not (REPO_ROOT / "node_modules").is_dir():
        _info("安装前端依赖 (npm install)...")
        _run_checked([npm, "install"], cwd=REPO_ROOT)
    else:
        _info("前端 node_modules 已存在，跳过 npm install。")
    return npm


def _wait_health(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 45.0) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{probe_host}:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.6)
    return False


def _terminate_tree(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        pass


def print_check_summary(device: str, explicit_py: str | None) -> int:
    py310 = _find_python310(explicit_py)
    node = shutil.which("node")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
    git = shutil.which("git")
    tp_ok = _third_party_ready()
    weights_ok = all(p.is_dir() and any(p.iterdir()) for _, p in KEY_WEIGHT_DIRS)

    print("=== Group A001-009-090 环境就绪自检 ===")
    print(f"  仓库根目录      : {REPO_ROOT}")
    print(f"  计算设备        : {device} (GPU 检测: {'有' if _detect_cuda_gpu() else '无'})")
    print(f"  Python 3.10     : {py310 if py310 else '缺失（需安装 Python 3.10 或传 --python）'}")
    print(f"  后端虚拟环境    : {_venv_python(VENV_DIR) if _venv_python(VENV_DIR).is_file() else '尚未创建（run_all.py 会自动创建）'}")
    print(f"  Git             : {git or '缺失'}")
    print(f"  Node / npm      : {node or '缺失'} / {npm or '缺失'}")
    print(f"  node_modules    : {'已安装' if (REPO_ROOT / 'node_modules').is_dir() else '尚未安装（run_all.py 会自动执行 npm install）'}")
    print(f"  third_party/    : {'已就位' if tp_ok else '尚未拉取（run_all.py 会自动克隆）'}")
    print(f"  checkpoints/    : {'已就位' if weights_ok else '缺失（需按 README 从百度网盘还原离线权重）'}")
    return 0 if (py310 and node and npm and git) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-click bootstrap and full-stack launcher for Group A001-009-090."
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="推理设备，默认自动检测 GPU")
    parser.add_argument("--host", default="127.0.0.1", help="后端监听地址（云主机部署可设为 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="后端端口（默认 8000）")
    parser.add_argument("--frontend-port", type=int, default=5173, help="前端开发服务器端口（默认 5173）")
    parser.add_argument("--python", dest="python_exe", default=None, help="显式指定 Python 3.10 可执行文件路径")
    parser.add_argument("--mirror", action="store_true", help="使用清华 PyPI 镜像加速 pip 安装")
    parser.add_argument("--offline", action="store_true", help="强制后端以 HF_HUB_OFFLINE=1 离线模式运行")
    parser.add_argument("--setup-only", action="store_true", help="仅完成环境安装与校验，不启动前后端服务")
    parser.add_argument("--skip-setup", action="store_true", help="跳过安装步骤，直接启动服务")
    parser.add_argument("--reinstall", action="store_true", help="强制重新安装后端 Python 依赖")
    parser.add_argument("--backend-only", action="store_true", help="仅启动后端服务")
    parser.add_argument("--frontend-only", action="store_true", help="仅启动前端服务")
    parser.add_argument("--check-only", action="store_true", help="仅检查当前环境就绪状态并退出")
    args = parser.parse_args()

    if args.backend_only and args.frontend_only:
        _error("--backend-only 与 --frontend-only 不能同时使用。")
        return 2

    device = _resolve_device(args.device)
    if args.check_only:
        return print_check_summary(device, args.python_exe)

    py_exe: Path | None = None
    npm_exe: str | None = None

    if not args.frontend_only:
        if not args.skip_setup:
            ensure_third_party()
            py_exe = ensure_backend_venv(device, args.python_exe, args.mirror, args.reinstall)
        else:
            py_exe = _find_python310(args.python_exe)
            if py_exe is None:
                _error("未找到可用的 Python 3.10 虚拟环境，请先去掉 --skip-setup 运行一次。")
                return 2
        check_weights_and_patch(py_exe)

    if not args.backend_only:
        if not args.skip_setup:
            npm_exe = ensure_frontend_deps()
        else:
            npm_exe = _npm_exe()

    if args.setup_only:
        _info("一键环境准备完成！下次直接运行本脚本即可同时启动前后端。")
        return 0

    procs: list[subprocess.Popen] = []

    def _shutdown(*_a) -> None:
        _info("正在停止前后端服务...")
        for p in reversed(procs):
            _terminate_tree(p)

    signal.signal(signal.SIGINT, lambda *_: (_shutdown(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: (_shutdown(), sys.exit(0)))

    try:
        if not args.frontend_only and py_exe is not None:
            backend_cmd = [
                str(py_exe),
                str(ALG_ROOT / "start_backend.py"),
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--device",
                device,
            ]
            if args.offline:
                backend_cmd.append("--offline")
            _info("启动后端算法服务...")
            backend_proc = subprocess.Popen(backend_cmd, cwd=str(REPO_ROOT))
            procs.append(backend_proc)
            if _wait_health(args.host, args.port, backend_proc):
                _info(f"后端服务已就绪: http://127.0.0.1:{args.port}/health")
            else:
                if backend_proc.poll() is not None:
                    _error(f"后端服务异常退出（exit code={backend_proc.returncode}）。")
                    return backend_proc.returncode or 1
                _warn("等待后端 /health 超时（可能仍在加载模型），继续启动前端...")

        if not args.backend_only and npm_exe is not None:
            frontend_cmd = [npm_exe, "run", "dev", "--", "--port", str(args.frontend_port)]
            _info("启动课程前端服务...")
            frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(REPO_ROOT))
            procs.append(frontend_proc)

        print("\n============================================================", flush=True)
        if not args.backend_only:
            print(f"  前端页面地址 : http://127.0.0.1:{args.frontend_port}", flush=True)
        if not args.frontend_only:
            print(f"  后端健康检查 : http://127.0.0.1:{args.port}/health", flush=True)
            print(f"  算法处理接口 : http://127.0.0.1:{args.port}/api/process", flush=True)
        print("  按 Ctrl+C 可同时停止前后端服务。", flush=True)
        print("============================================================\n", flush=True)

        while True:
            for p in procs:
                rc = p.poll()
                if rc is not None:
                    _warn(f"子进程 (PID={p.pid}) 已退出（exit code={rc}），正在清理其余进程...")
                    _shutdown()
                    return rc
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()
        return 0
    finally:
        _shutdown()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        _error(f"命令执行失败（exit code={exc.returncode}）")
        sys.exit(exc.returncode)
    except RuntimeError as exc:
        _error(str(exc))
        sys.exit(1)
