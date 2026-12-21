"""Build the course frontend in an independent copy, with an absolute configured endpoint."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlsplit

PROJECT=Path(__file__).resolve().parents[4]
METHOD="group_a046_discretewm.json"


def check_endpoint(value):
    url=urlsplit(value)
    if (url.scheme not in ("http","https") or not url.hostname or url.username is not None
            or url.password is not None or url.path!="/api/process" or url.query or url.fragment):
        raise ValueError("Endpoint must be an absolute HTTP(S) URL ending at /api/process.")
    if url.scheme=="http":
        try:
            loopback=ipaddress.ip_address(url.hostname).is_loopback
        except ValueError:
            loopback=url.hostname=="localhost"
        if not loopback:
            raise ValueError("Use HTTPS for a non-loopback browser endpoint.")
    return value


def overlay(stage, project, endpoint):
    public=stage/"public"
    origin=project/"public"
    path=public/"methods"/METHOD
    method=json.loads((origin/"methods"/METHOD).read_text(encoding="utf-8"))
    method["adapter"]["endpoint"]=check_endpoint(endpoint)
    path.write_text(json.dumps(method,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    index=public/"methods"/"index.json"
    methods=json.loads(index.read_text(encoding="utf-8"))
    if METHOD not in methods:
        methods.append(METHOD)
    index.write_text(json.dumps(methods,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    sample_dir=Path("samples/group_a046_discretewm")
    shutil.copytree(origin/sample_dir,public/sample_dir,dirs_exist_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--endpoint",required=True)
    p.add_argument("--reuse-local-node-modules",action="store_true")
    a=p.parse_args()
    check_endpoint(a.endpoint)
    if a.stage.exists():
        p.error("Use a new staging directory, separate from the source checkout.")
    # Copy the frontend only; the course checkout may contain corpora and model weights.
    a.stage.mkdir(parents=True)
    for name in ("src", "public", "tests", "scripts"):
        source = a.upstream / name
        if source.is_dir():
            shutil.copytree(source, a.stage / name)
    for name in ("package.json", "pnpm-lock.yaml", "package-lock.json", "index.html", "vite.config.js"):
        source = a.upstream / name
        if source.is_file():
            shutil.copy2(source, a.stage / name)
    overlay(a.stage,PROJECT,a.endpoint)
    if (a.stage / "pnpm-lock.yaml").is_file():
        executable = shutil.which("corepack.cmd" if os.name == "nt" else "corepack")
        if executable is None:
            raise RuntimeError("Corepack is required for the pinned pnpm lockfile.")
        command = [executable, "pnpm@10.12.4"]
        # Relinking from pnpm's cache avoids copying Windows junctions that point to the old checkout.
        install = ["install", "--frozen-lockfile"]
        if a.reuse_local_node_modules:
            install.append("--offline")
        subprocess.run(command + install, cwd=a.stage, check=True)
    elif (a.stage / "package-lock.json").is_file():
        executable = shutil.which("npm.cmd" if os.name == "nt" else "npm")
        if executable is None:
            raise RuntimeError("npm is required for package-lock.json.")
        command = [executable]
        subprocess.run(command + ["ci"], cwd=a.stage, check=True)
    else:
        raise RuntimeError("No supported lockfile was supplied.")
    for script in ("test", "build"):
        subprocess.run(command + ["run", script], cwd=a.stage, check=True)
    print(a.stage/"dist")

if __name__=="__main__":
    main()
