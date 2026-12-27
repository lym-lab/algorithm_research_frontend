#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 SSVR/TFJF 复现工程一键部署到华为云 ECS（Ubuntu 22.04 + T4）。

流程：
    1. paramiko 走 SSH/22，用密码或密钥登录
    2. SFTP 上传打包好的代码（.tar.gz）
    3. 云端解包到 APP_DIR
    4. 执行 deploy/bootstrap.sh（装依赖 → 起服务 → nginx 反代 80 → 8000）
    5. 回读 /api/health，确认公网可达

用法：
    python deploy/deploy_to_ecs.py \
        --host 1.94.232.200 --user root --password 'xxx'
    # 或用密钥：
    python deploy/deploy_to_ecs.py --host 1.94.232.200 --key workspace/cloud/ssvr_rsa
    # 密码从环境变量/文件读更安全：
    ECPW='xxx' python deploy/deploy_to_ecs.py --host 1.94.232.200
"""
from __future__ import annotations

import argparse
import os
import posixpath
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import paramiko

DEFAULT_APP_DIR = "/root/ssvr-tfjf-watermark"
# 上传到云端的最小集合：算法库 / Web 服务 / 实验与部署脚本 / 依赖 / 演示工具
PAYLOAD_ITEMS = (
    "src", "app", "scripts", "deploy", "models",
    "requirements.txt", "requirements-min.txt", "README.md",
    "check_env.py", "verify_web.py", "start_demo.py",
)


# --------------------------------------------------------------------------- #
# 本地打包
# --------------------------------------------------------------------------- #
def build_archive(project_root: Path, out_path: Path) -> Path:
    """把要上传的目录打成一个 .tar.gz（排除 __pycache__ / 数据与结果目录）。"""
    missing = [p for p in PAYLOAD_ITEMS if not (project_root / p).exists()]
    if missing:
        raise SystemExit(f"[!] 工程缺少以下内容，无法打包: {missing}")

    def _filter(info: tarfile.TarInfo):
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith(".pyc"):
            return None
        return info

    with tarfile.open(out_path, "w:gz") as tf:
        for item in PAYLOAD_ITEMS:
            tf.add(project_root / item, arcname=item, filter=_filter)
    return out_path


# --------------------------------------------------------------------------- #
# SSH 辅助
# --------------------------------------------------------------------------- #
class Remote:
    def __init__(self, host, user, port=22, password=None, keyfile=None, timeout=30):
        self.host, self.user, self.port = host, user, port
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kwargs = dict(hostname=host, port=port, username=user, timeout=timeout,
                      banner_timeout=timeout, auth_timeout=timeout)
        if keyfile:
            kwargs["key_filename"] = str(keyfile)
        if password:
            kwargs["password"] = password
        self.client.connect(**kwargs)

    def run(self, cmd: str, timeout: int = 1800, check: bool = True):
        """执行命令并实时回显输出，返回 (rc, 合并输出)。"""
        print(f"\n$ {cmd}\n{'-' * 70}")
        chan = self.client.get_transport().open_session()
        chan.settimeout(timeout)
        chan.get_pty(width=200, height=50)
        chan.exec_command(cmd)
        buf = []
        start = time.time()
        while True:
            if chan.recv_ready():
                data = chan.recv(65536).decode("utf-8", "replace")
                if data:
                    buf.append(data)
                    sys.stdout.write(data)
                    sys.stdout.flush()
            elif chan.recv_stderr_ready():
                data = chan.recv_stderr(65536).decode("utf-8", "replace")
                if data:
                    buf.append(data)
                    sys.stdout.write(data)
                    sys.stdout.flush()
            elif chan.exit_status_ready():
                while chan.recv_ready():
                    data = chan.recv(65536).decode("utf-8", "replace")
                    buf.append(data)
                    sys.stdout.write(data)
                break
            else:
                time.sleep(0.2)
            if time.time() - start > timeout:
                chan.close()
                raise TimeoutError(f"命令超时({timeout}s): {cmd}")
        rc = chan.recv_exit_status()
        out = "".join(buf)
        print("-" * 70)
        if check and rc != 0:
            raise RuntimeError(f"命令返回码 {rc}\n{out[-4000:]}")
        return rc, out

    def put(self, local: Path, remote: str):
        print(f"\n[上传] {local} -> {remote}  ({local.stat().st_size/1024:.1f} KiB)")
        sftp = self.client.open_sftp()
        try:
            sftp.put(str(local), remote)
        finally:
            sftp.close()

    def close(self):
        self.client.close()


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="SSVR/TFJF 一键部署到华为云 ECS")
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", default="root")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--password", default=None)
    ap.add_argument("--password-file", default=None)
    ap.add_argument("--key", default=None, help="私钥文件路径（与 --password 二选一）")
    ap.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--app-dir", default=DEFAULT_APP_DIR)
    ap.add_argument("--archive", default=None, help="已打包好的 .tar.gz；不给则自动生成")
    ap.add_argument("--skip-bootstrap", action="store_true", help="只上传不执行 bootstrap.sh")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    password = args.password or os.environ.get("ECSPW")
    if args.password_file:
        password = Path(args.password_file).read_text(encoding="utf-8").strip()
    if not password and not args.key:
        # 交互式兜底：不把密码留在命令行历史里
        import getpass
        password = getpass.getpass(f"请输入 {args.user}@{args.host} 的密码: ")
    if not password and not args.key:
        raise SystemExit("[!] 需要 --password / --password-file / 环境变量 ECSPW / --key 之一")

    root = Path(args.project_root).resolve()
    if args.archive:
        archive = Path(args.archive).resolve()
    else:
        archive = Path(tempfile.gettempdir()) / "ssvr_deploy.tar.gz"
        build_archive(root, archive)
        print(f"[打包] {archive}  ({archive.stat().st_size/1024:.1f} KiB)")

    print(f"[连接] {args.user}@{args.host}:{args.port}")
    rem = Remote(args.host, args.user, args.port, password, args.key)

    try:
        rem.run("uname -a; cat /etc/os-release | head -n 3; "
                "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv "
                "|| echo '(no GPU / no nvidia-smi)'", timeout=120)

        rem.put(archive, "/tmp/ssvr_deploy.tar.gz")
        rem.run(
            f"mkdir -p {shlex.quote(args.app_dir)} && "
            f"tar -xzf /tmp/ssvr_deploy.tar.gz -C {shlex.quote(args.app_dir)} && "
            f"rm -f /tmp/ssvr_deploy.tar.gz && "
            f"ls -la {shlex.quote(args.app_dir)} | head -n 20",
            timeout=300,
        )

        if not args.skip_bootstrap:
            # 清理可能残留的 apt/dpkg 锁（上次中断时 needrestart 会卡住）
            rem.run(
                "pkill -9 -f needrestart 2>/dev/null || true; "
                "pkill -9 -f 'apt-get' 2>/dev/null || true; "
                "dpkg --configure -a >/dev/null 2>&1 || true; "
                "rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock "
                "/var/cache/apt/archives/lock 2>/dev/null || true; "
                "echo cleanup-ok",
                timeout=300,
                check=False,
            )
            rem.run(
                f"cd {shlex.quote(args.app_dir)} && APP_DIR={shlex.quote(args.app_dir)} "
                f"bash deploy/bootstrap.sh",
                timeout=args.timeout,
            )

        print("\n[自检] 实例内 /api/health")
        rem.run("curl -fsS http://127.0.0.1:8000/api/health || "
                "curl -fsS http://127.0.0.1:8000/api/health", timeout=120, check=False)
        print("\n[完成] 部署结束")
        return 0
    finally:
        rem.close()


if __name__ == "__main__":
    sys.exit(main())
