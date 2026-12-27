#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 THCHS-30 测试子集传到华为云 ECS，在云端跑一遍案例研究，拿到 PESQ 指标
（本机 Windows 没有 MSVC，pesq 编译不了；云端 Ubuntu 有 gcc，可以编译）。

流程：
    1. 本地打包 data/thchs30
    2. SFTP 上传 -> 云端解包
    3. 云端用 venv 里的 python 跑 scripts/run_case_study.py（此时 pesq 可用）
    4. SFTP 把 case_study.csv / case_study.json / figures/case_study.png 拉回本地

用法：
    python deploy/cloud_case_study.py --host 1.94.232.200 --user root --password 'xxx'
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import tarfile
import tempfile
from pathlib import Path

import paramiko

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_to_ecs import build_archive  # noqa: E402

REMOTE_ROOT = "/root/ssvr-tfjf-watermark"
REMOTE_DATA = f"{REMOTE_ROOT}/data/thchs30"


def make_data_archive(data_dir: Path, out: Path) -> Path:
    """Pack the wav subset for the cloud.

    The local ``manifest.txt`` stores Windows-style relative paths
    (``data\\thchs30\\wav\\x.wav``).  Linux cannot resolve those, so the
    manifest written into the archive is normalised to forward slashes and
    relative to the remote project root.
    """
    with tarfile.open(out, "w:gz") as tf:
        tf.add(data_dir / "wav", arcname="wav")
        raw = (data_dir / "manifest.txt").read_text(encoding="utf-8").split()
        lines = []
        for ln in raw:
            if not ln.strip():
                continue
            # "data\thchs30\wav\A19_233.wav" -> "data/thchs30/wav/A19_233.wav"
            posix = ln.replace("\\", "/")
            if "/wav/" in posix:
                head, name = posix.split("/wav/", 1)
                posix = "data/thchs30/wav/" + name
            lines.append(posix)
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        info = tarfile.TarInfo(name="manifest.txt")
        info.size = len(payload)
        info.mode = 0o644
        import io
        tf.addfile(info, io.BytesIO(payload))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", default="root")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--password", default=None)
    ap.add_argument("--password-file", default=None)
    ap.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--num-utts", type=int, default=10)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--install-torch", action="store_true",
                    help="在云端安装匹配 CUDA 11.4 的 torch（cu117），用于 GPU 判决层")
    ap.add_argument("--skip-detector", action="store_true",
                    help="不加载判决层模型（云端没有 torch 时用，只算 BER/SNR/PESQ）")
    ap.add_argument("--out-suffix", default="",
                    help="回拉文件名后缀，避免覆盖本地已有结果")
    ap.add_argument("--skip-sync", action="store_true", help="不上传代码，只跑已有的")
    args = ap.parse_args()

    password = args.password or os.environ.get("ECSPW")
    if args.password_file:
        password = Path(args.password_file).read_text(encoding="utf-8").strip()
    if not password:
        import getpass
        password = getpass.getpass(f"请输入 {args.user}@{args.host} 的密码: ")

    root = Path(args.project_root).resolve()
    data_dir = Path(args.data_dir) if args.data_dir else root / "data" / "thchs30"
    out_dir = Path(args.out_dir) if args.out_dir else root / "results"

    archive = Path(tempfile.gettempdir()) / "thchs30_subset.tar.gz"
    make_data_archive(data_dir, archive)
    print(f"[打包] {archive} ({archive.stat().st_size/1024/1024:.1f} MB)")

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=args.host, port=args.port, username=args.user,
                password=password, timeout=30, banner_timeout=30, auth_timeout=30)

    def run(cmd: str, timeout: int = 3600):
        print(f"\n$ {cmd}\n{'-'*70}")
        chan = cli.get_transport().open_session()
        chan.settimeout(timeout)
        chan.get_pty(width=200, height=50)
        chan.exec_command(cmd)
        buf = []
        while True:
            if chan.recv_ready():
                d = chan.recv(65536).decode("utf-8", "replace")
                buf.append(d); sys.stdout.write(d); sys.stdout.flush()
            elif chan.recv_stderr_ready():
                d = chan.recv_stderr(65536).decode("utf-8", "replace")
                buf.append(d); sys.stdout.write(d); sys.stdout.flush()
            elif chan.exit_status_ready():
                while chan.recv_ready():
                    d = chan.recv(65536).decode("utf-8", "replace")
                    buf.append(d); sys.stdout.write(d)
                break
        rc = chan.recv_exit_status()
        print("-" * 70)
        if rc != 0:
            raise RuntimeError(f"命令失败 rc={rc}\n{''.join(buf)[-3000:]}")
        return "".join(buf)

    try:
        sftp = cli.open_sftp()

        if not args.skip_sync:
            code = Path(tempfile.gettempdir()) / "ssvr_code.tar.gz"
            build_archive(root, code)
            print(f"\n[同步] {code} ({code.stat().st_size/1024:.1f} KB) -> {REMOTE_ROOT}")
            sftp.put(str(code), "/tmp/ssvr_code.tar.gz")
            sftp.close()
            run(f"tar -xzf /tmp/ssvr_code.tar.gz -C {REMOTE_ROOT} && "
                f"rm -f /tmp/ssvr_code.tar.gz && echo code-synced")
            sftp = cli.open_sftp()

        print(f"[上传] {archive} -> /tmp/thchs30.tar.gz")
        sftp.put(str(archive), "/tmp/thchs30.tar.gz")
        sftp.close()

        run(f"mkdir -p {REMOTE_DATA} && tar -xzf /tmp/thchs30.tar.gz -C {REMOTE_DATA} "
            f"&& rm -f /tmp/thchs30.tar.gz && ls {REMOTE_DATA}/wav | wc -l")

        run(f"cd {REMOTE_ROOT} && .venv/bin/python -c "
            f"'import pesq, sys; print(\"pesq ok\", pesq.__file__)'")

        if args.install_torch:
            print("\n[安装 torch cu117 —— 匹配 Tesla 驱动 470 / CUDA 11.4]")
            run(f"cd {REMOTE_ROOT} && .venv/bin/pip install torch==2.0.1 "
                f"--index-url https://download.pytorch.org/whl/cu117 "
                f"--trusted-host download.pytorch.org", timeout=3600)
            run(f"cd {REMOTE_ROOT} && .venv/bin/python -c "
                f"'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), "
                f"torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"\")'")

        detector_arg = "" if args.skip_detector else " --detector models/detector.pt"
        run(f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/src "
            f".venv/bin/python scripts/run_case_study.py "
            f"--manifest data/thchs30/manifest.txt --num-utts {args.num_utts} "
            f"--out results{detector_arg}", timeout=3600)

        print("\n[拉回] 云端结果")
        sftp = cli.open_sftp()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "figures").mkdir(parents=True, exist_ok=True)
        sfx = args.out_suffix
        for remote, local in [
            (f"{REMOTE_ROOT}/results/case_study.csv", out_dir / f"case_study{sfx}.csv"),
            (f"{REMOTE_ROOT}/results/case_study.json", out_dir / f"case_study{sfx}.json"),
            (f"{REMOTE_ROOT}/results/figures/case_study.png", out_dir / "figures" / f"case_study{sfx}.png"),
        ]:
            try:
                sftp.get(remote, str(local))
                print(f"  {remote} -> {local}  ({local.stat().st_size} bytes)")
            except Exception as exc:
                print(f"  [warn] {remote}: {exc}")
        sftp.close()
        print("\n[完成] 云端案例研究（含 PESQ）已拉回本地")
        return 0
    finally:
        cli.close()


if __name__ == "__main__":
    sys.exit(main())
