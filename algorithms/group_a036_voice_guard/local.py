"""Launch A036 from the course repository using a local bundle and a pinned backend."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REPO = 'https://github.com/Abyss-sword/Voice-Guard.git'
REVISION = 'ae7dd0450ff9f48f6d827abbc16627e2ec2be198'
PREVIOUS_REVISION = '00e852f74177bc1630d0c1c3b51f25c22269f782'
BUNDLE_SHA256 = 'b3ba15f216ee5cfe07811e984ba1281db923c643c13194a93a307eade451e47a'
DEFAULT_SOURCE = ROOT / '.local-a036' / 'Voice-Guard'


def checkout(path):
    if not shutil.which('git'):
        raise SystemExit('Git is required. Install Git and reopen the terminal.')
    if not path.exists():
        print('Fetching Voice Guard backend at', REVISION, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', '-q', str(path)], check=True)
    if not (path / '.git').exists():
        raise SystemExit(f'Expected a Git checkout at {path}. See README for --source.')
    git = ['git', '-C', str(path)]
    head = subprocess.run([*git, 'rev-parse', '--verify', '-q', 'HEAD'], capture_output=True, text=True)
    upgrade = path == DEFAULT_SOURCE and head.stdout.strip() == PREVIOUS_REVISION
    if upgrade and subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=no']):
        raise SystemExit('Local changes in the cached backend. Commit or stash them before updating.')
    if path == DEFAULT_SOURCE and (head.returncode or upgrade):
        subprocess.run([*git, 'fetch', '--depth=1', '--no-tags', REPO, REVISION], check=True)
        subprocess.run([*git, 'checkout', '--detach', REVISION], check=True)
    elif head.stdout.strip() != REVISION:
        raise SystemExit(f'Backend at {path} does not match {REVISION}. Use a fresh checkout with --source.')
    if not (path / 'scripts/demo.py').is_file():
        raise SystemExit(f'Incomplete Voice Guard checkout at {path}.')


def validate_device(device):
    if device == 'cpu':
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check nvidia-smi and the PyTorch wheel, or select --device cpu.')
    try:
        torch.ones(1, device='cuda').sum().item()
    except RuntimeError as exc:
        raise SystemExit(f'CUDA test failed: {exc}') from exc
    print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__,
          'CUDA:', torch.version.cuda, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, default=ROOT / 'VoiceGuard-A036.zip')
    ap.add_argument('--source', type=Path, help='Existing backend Git checkout at the pinned revision')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--port', type=int, default=8020, help='Loopback API port on the inference host')
    ap.add_argument('--threads', type=int, default=2, help='CPU threads for math libraries')
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error('--port must be in 1..65535')
    if args.threads < 1:
        ap.error('--threads must be positive')
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        ap.error('Use Python 3.10, 3.11 or 3.12 in a virtual environment.')
    bundle = args.bundle.resolve()
    if not bundle.is_file():
        ap.error(f'Missing {bundle}. Download VoiceGuard-A036.zip from Baidu (README) or pass --bundle PATH.')
    digest = hashlib.sha256()
    with bundle.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != BUNDLE_SHA256:
        ap.error('Wrong VoiceGuard-A036.zip SHA-256. Download the original archive again.')
    if args.source and not args.source.is_dir():
        ap.error('--source must be an existing checkout of Voice-Guard')
    source = args.source.resolve() if args.source else DEFAULT_SOURCE
    # A non-empty, verified bundle is passed explicitly. No ECS or Hugging Face downloads.
    os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    validate_device(args.device)
    checkout(source)
    print(f'Local A036 API: http://127.0.0.1:{args.port}/health', flush=True)
    print('Results:', source / 'outputs/platform_jobs', flush=True)
    subprocess.run([sys.executable, 'scripts/demo.py', '--device', args.device,
                    '--bundle', str(bundle), '--port', str(args.port)], cwd=source, check=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
