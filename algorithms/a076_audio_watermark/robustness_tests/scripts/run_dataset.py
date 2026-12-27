"""Run the configured samples in isolated processes; keep full per-sample logs."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 4:
        raise ValueError('Use 1–4 local processes')
    config_path = args.config.resolve()
    base = config_path.parent
    cfg = json.loads(config_path.read_text(encoding='utf-8-sig'))
    batch = (base / cfg.get('output', 'runs_real')).resolve() / datetime.now(timezone.utc).strftime('batch_%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True, exist_ok=False)
    cfg['adapter'] = str((base / cfg['adapter']).resolve())
    for sample in cfg['samples']:
        for key in ['reference', 'marked', 'key', 'watermark_bits', 'platform_wav']:
            if key in sample:
                sample[key] = str((base / sample[key]).resolve())
    manifest = {'source_config': str(config_path), 'jobs': args.jobs, 'batch_directory': str(batch), 'samples': []}
    for sample in cfg['samples']:
        if not sample['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in sample['id']):
            raise ValueError('Unsafe sample ID')
        local = dict(cfg, samples=[sample], output=str(batch / sample['id']))
        target = batch / (sample['id'] + '.config.json')
        target.write_text(json.dumps(local, indent=2), encoding='utf-8')
        manifest['samples'].append({'id': sample['id'], 'config': str(target), 'log': str(batch / (sample['id'] + '.log'))})
    (batch / 'batch_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

    def run(item):
        with Path(item['log']).open('w', encoding='utf-8') as log:
            process = subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('run_attacks.py')),
                                      '--config', item['config']], stdout=log, stderr=subprocess.STDOUT,
                                     env=environment)
        print(item['id'], 'process exited', process.returncode, flush=True)
        return {'id': item['id'], 'exit_code': process.returncode}

    print('Batch:', batch, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, manifest['samples']))
    (batch / 'batch_completion.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    if any(r['exit_code'] for r in results):
        raise RuntimeError('A sample process failed; inspect its log')
    print('All sample processes finished:', batch, flush=True)


if __name__ == '__main__':
    main()
