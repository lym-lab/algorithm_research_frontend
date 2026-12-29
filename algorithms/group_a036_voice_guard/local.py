"""Run the bundled A036 backend, or recompute the published scores offline."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

METHOD = Path(__file__).resolve().parent
ROOT = METHOD.parents[1]
RUNTIME = ROOT / '.local-a036' / 'runtime'
BUNDLE_SHA256 = 'b3ba15f216ee5cfe07811e984ba1281db923c643c13194a93a307eade451e47a'


def restore(bundle):
    if not bundle.is_file():
        raise SystemExit(f'Missing {bundle}. See README for VoiceGuard-A036.zip or use --bundle PATH.')
    digest = hashlib.sha256()
    with bundle.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != BUNDLE_SHA256:
        raise SystemExit('Invalid VoiceGuard-A036.zip. Download the original archive again.')
    with ZipFile(bundle) as archive:
        for member in archive.infolist():
            dest = (RUNTIME / member.filename).resolve()
            if RUNTIME not in dest.parents:
                raise ValueError(member.filename)
            if member.is_dir():
                continue
            if dest.is_file() and dest.read_bytes() == archive.read(member):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix + '.part')
            with archive.open(member) as src, partial.open('wb') as out:
                shutil.copyfileobj(src, out)
            partial.replace(dest)


def review():
    import json
    command = [sys.executable, 'tools/paired_full_report.py', '--read',
               'docs/evidence/2026-12-13-blind/vg-full.json']
    report = json.loads(subprocess.check_output(command, cwd=METHOD))
    rows = dict(report['original'], full=report['full'])
    print('Method           Defended       Reference OK    MOS     WER')
    for key in ('vg', 'full', 'projection', 'feedback', 'adaptive'):
        r = rows[key]
        n, total = r['success'], r['eligible']
        print(f"{key:14} {n:2}/{total} ({n/total:5.1%})    {r['quality']:2}/40         "
              f"{r['mos']:.3f}   {r['wer']:.2%}")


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
    ap.add_argument('--review', action='store_true', help='Recompute five results without weights or third-party packages')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--port', type=int, default=8020, help='Loopback API port on the inference host')
    ap.add_argument('--threads', type=int, default=2, help='CPU threads for math libraries')
    args = ap.parse_args()
    if args.review:
        return review()
    if not 1 <= args.port <= 65535:
        ap.error('--port must be in 1..65535')
    if args.threads < 1:
        ap.error('--threads must be positive')
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        ap.error('Use Python 3.10, 3.11 or 3.12 in a virtual environment.')
    restore(args.bundle.resolve())
    os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    validate_device(args.device)
    print(f'Local A036 API: http://127.0.0.1:{args.port}/health', flush=True)
    print('Results:', RUNTIME / 'outputs/platform_jobs', flush=True)
    # ECAPA's packaged YAML resolves checkpoints/ecapa-local relative to the process.
    subprocess.run([sys.executable, '-u', METHOD / 'adapter.py', '--device', args.device,
                    '--host', '127.0.0.1', '--port', str(args.port),
                    '--model-dir', 'checkpoints/adain-vc-official',
                    '--registry', 'outputs/registry.npz', '--attack-registry', 'outputs/registry_vc.npz',
                    '--vctk', 'data/VCTK22'], cwd=RUNTIME, check=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
