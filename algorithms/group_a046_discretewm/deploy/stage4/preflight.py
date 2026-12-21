"""Read-only target-machine checks for the Stage 4 CPU release."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend', type=Path)
    parser.add_argument('--base', help='Optional running service URL, e.g. http://127.0.0.1:8000')
    args = parser.parse_args()
    checks = {'python': sys.version, 'architecture': platform.machine(), 'platform': platform.system()}
    missing = []
    for package in ('numpy', 'scipy', 'flask', 'waitress'):
        try:
            checks[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package)
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        run = subprocess.run([ffmpeg, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=20)
        checks['ffmpeg_libmp3lame'] = run.returncode == 0 and 'libmp3lame' in run.stdout
    else:
        checks['ffmpeg_libmp3lame'] = False
    if not checks['ffmpeg_libmp3lame']:
        missing.append('ffmpeg with libmp3lame')
    checks['node'] = bool(shutil.which('node'))
    checks['nginx'] = bool(shutil.which('nginx'))
    if args.frontend:
        checks['frontend_ready'] = (args.frontend/'index.html').is_file()
        checks['frontend_bytes'] = sum(path.stat().st_size for path in args.frontend.rglob('*') if path.is_file())
        if not checks['frontend_ready']:
            missing.append('frontend index.html')
    if args.base:
        for path in ('healthz','readyz'):
            try:
                with urlopen(args.base.rstrip('/')+'/'+path, timeout=8) as response:
                    checks[path] = json.load(response)
            except (OSError, ValueError) as error:
                checks[path] = str(error)
                missing.append(path)
        if isinstance(checks.get('readyz'), dict) and checks['readyz'].get('cpu') != 'ready':
            missing.append('CPU readiness')
    checks['missing_required'] = missing
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 1 if missing else 0


if __name__ == '__main__':
    raise SystemExit(main())
