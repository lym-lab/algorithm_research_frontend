#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# 把 THCHS-30 音频数据目录上传到华为云 ECS
#
# 为什么要单独一个脚本：
#     deploy/deploy_to_ecs.py 打包时会**排除 data/**（音频有 20 MB，传到
#     GitHub 也不合适），所以云端部署完代码后还需要单独把音频推上去，
#     否则「⚡ 一键演示」只能用内置合成载波，SNR 与报告数值不一致。
#
# 用法：
#     python deploy/push_data.py --host <EIP> --user root --password-file <密码文件>
#     或
#     $env:ECSPW = '<密码>'; python deploy/push_data.py --host <EIP>
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import paramiko

DEFAULT_APP_DIR = "/root/ssvr-tfjf-watermark"


def _resolve_password(args: argparse.Namespace) -> str:
    if args.password:
        return args.password
    if args.password_file:
        return Path(args.password_file).read_text(encoding="utf-8").strip()
    env = os.environ.get("ECSPW")
    if env:
        return env.strip()
    raise SystemExit("[!] 未提供密码：请用 --password / --password-file 或环境变量 ECSPW")


def main() -> int:
    ap = argparse.ArgumentParser(description="上传 THCHS-30 音频数据到 ECS")
    ap.add_argument("--host", required=True, help="ECS 公网 EIP")
    ap.add_argument("--user", default="root")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--password", default=None)
    ap.add_argument("--password-file", default=None)
    ap.add_argument("--src", default=None,
                    help="本地音频目录；默认 <工程根>/data/thchs30/wav")
    ap.add_argument("--app-dir", default=DEFAULT_APP_DIR)
    ap.add_argument("--remote-rel", default="data/thchs30/wav",
                    help="远端相对 APP_DIR 的目录；应用期望 data/thchs30/wav"
                         "（src/wm/sample.py 读 <root>/data/thchs30/wav）")
    ap.add_argument("--ext", default=".wav")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    src = Path(args.src).resolve() if args.src else root / "data" / "thchs30" / "wav"
    if not src.is_dir():
        raise SystemExit(f"[!] 本地数据目录不存在：{src}")
    files = sorted(p for p in src.iterdir() if p.suffix.lower() == args.ext)
    if not files:
        raise SystemExit(f"[!] {src} 下没有 {args.ext} 文件")

    total_mb = sum(p.stat().st_size for p in files) / 1024 / 1024
    print(f"[data] 待上传 {len(files)} 个文件，共 {total_mb:.1f} MB -> {args.host}")

    pw = _resolve_password(args)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = dict(hostname=args.host, port=args.port, username=args.user,
                  timeout=30, password=pw)
    client.connect(**kwargs)
    print("[data] SSH 已连接")

    remote_dir = f"{args.app_dir.rstrip('/')}/{args.remote_rel.strip('/')}"
    sftp = client.open_sftp()
    try:
        # 递归建目录
        parts = remote_dir.strip("/").split("/")
        cur = ""
        for part in parts:
            cur += "/" + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)
        print(f"[data] 远端目录就绪：{remote_dir}")

        t0 = time.time()
        for i, p in enumerate(files, 1):
            sftp.put(str(p), f"{remote_dir}/{p.name}")
            if i % 10 == 0 or i == len(files):
                print(f"[data] {i}/{len(files)} 已上传")
        sftp.close()

        _, out, _ = client.exec_command(
            f"ls -1 {remote_dir} | wc -l; du -sh {remote_dir}")
        n = out.read().decode().strip()
        size = out.read().decode().strip()
        print(f"[data] 完成：远端 {n} 个文件 / {size}，耗时 {time.time()-t0:.1f}s")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
