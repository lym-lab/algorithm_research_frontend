"""Launch both loopback services. Run with the Python interpreter from the course venv."""

from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "algorithms/group_n037_firefly_audio/server.py"
VITE = ROOT / "node_modules/vite/bin/vite.js"


def main():
    node = shutil.which("node")
    if not node or not VITE.is_file():
        raise SystemExit("请先安装 Node.js 并在仓库根目录运行 npm install。")
    services = []
    try:
        services.append(subprocess.Popen([sys.executable, str(SERVER)], cwd=ROOT))
        services.append(subprocess.Popen([
            node, str(VITE), "--host", "127.0.0.1", "--port", "5173", "--strictPort",
            "--configLoader", "native",
        ], cwd=ROOT))
        print("服务启动后访问 http://127.0.0.1:5173/#/methods/group_n037_firefly_audio", flush=True)
        while all(service.poll() is None for service in services):
            time.sleep(0.3)
        raise SystemExit("服务已退出。请检查 Python 依赖和 8000、5173 端口。")
    except KeyboardInterrupt:
        pass
    finally:
        for service in services:
            if service.poll() is None:
                service.terminate()
            try:
                service.wait(timeout=5)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait()


if __name__ == "__main__":
    main()
