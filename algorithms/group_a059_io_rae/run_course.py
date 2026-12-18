"""Start or verify the course demo using a repository-local Python environment."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
import venv


ROOT = Path(__file__).resolve().parent


def prepare_python(dependencies):
    location = ROOT / ".venv"
    python = location / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(location)

    # Include shared requirements because the selected files reference them.
    digest = hashlib.sha256()
    for name in sorted(set(dependencies) | {"requirements.txt", "requirements-web.txt"}):
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    base_lock = ROOT / "deploy/requirements-offline-base.lock"
    offline_base = (sys.version_info[:2] == (3, 12) and platform.machine().lower() in {"amd64", "x86_64"}
                    and sys.platform in {"win32", "linux"} and base_lock.is_file() and (base_lock.parent / 'base-wheels').is_dir())
    if offline_base:
        digest.update(base_lock.read_bytes())
    marker = location / f"requirements-{digest.hexdigest()}.done"
    if not marker.exists():
        arguments = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
        remaining = dependencies
        if offline_base:
            subprocess.run([*arguments, "--no-index", "--find-links", str(base_lock.parent / "base-wheels"),
                            "--require-hashes", "-r", str(base_lock)], cwd=ROOT, check=True)
            remaining = [name for name in dependencies if name != "requirements-web.txt"]
        if remaining:
            for name in remaining:
                arguments.extend(("-r", name))
            subprocess.run(arguments, cwd=ROOT, check=True)
        subprocess.run([str(python), "-m", "pip", "check"], cwd=ROOT, check=True)
        marker.touch()
    return str(python)


def wait_ready(server, endpoint):
    deadline = monotonic() + 75
    while monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("The local service stopped during startup.")
        try:
            with urlopen(endpoint + "/api/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            sleep(0.4)
    raise RuntimeError("The local service did not pass its health check.")


def verify(python, command, port, with_asr, experiments):
    if port == 0:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([*command, "--port", str(port)], cwd=ROOT)
    try:
        wait_ready(server, endpoint)
        check = [python, "deploy/check_deploy.py", "--base-url", endpoint]
        if with_asr:
            check.extend(("--expect", "asr", "--check-locator"))
        subprocess.run(check, cwd=ROOT, check=True)
        subprocess.run([python, "check_platform.py", "--base-url", endpoint], cwd=ROOT, check=True)
        if experiments:
            subprocess.run([python, "verify_local_package.py"], cwd=ROOT, check=True)
            subprocess.run([python, "-c", "import json; from bonus_verify import verify; print(json.dumps(verify(), indent=2))"], cwd=ROOT, check=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    print("Course checks passed.")


def main():
    if sys.version_info < (3, 12):
        raise SystemExit("This project requires Python 3.12 or newer.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Local port. Defaults to 8765, or a free port for checks.")
    parser.add_argument("--check", action="store_true", help="Run the web acceptance checks and exit.")
    parser.add_argument("--experiments", action="store_true", help="Also verify the bundled real-speech experiments.")
    parser.add_argument("--with-asr", action="store_true", help="Enable the pinned Whisper tiny.en English locator.")
    parser.add_argument("--model-dir", type=Path, help="Use an existing verified tiny.en model directory.")
    args = parser.parse_args()
    if args.port is not None and not 1024 <= args.port <= 65535:
        parser.error("--port must be in the range 1024–65535.")
    if args.experiments and not args.check:
        parser.error("--experiments requires --check.")
    dependencies = ["requirements-web.txt", "requirements-review.txt"]
    if args.with_asr or args.model_dir:
        dependencies.append("requirements-asr.txt")

    python = prepare_python(dependencies)
    command = [python, "web_app.py"]
    if args.with_asr or args.model_dir:
        if args.model_dir:
            model_dir = args.model_dir.resolve(strict=True)
        else:
            model_dir = subprocess.check_output(
                [python, "-X", "utf8", "fetch_course_model.py"], cwd=ROOT, encoding="utf-8"
            ).strip().splitlines()[-1]
        command.extend(("--model-dir", str(model_dir)))
    if args.check:
        verify(python, command, args.port or 0, len(command) > 2, args.experiments)
    else:
        subprocess.run([*command, "--port", str(args.port or 8765)], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
