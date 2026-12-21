import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

SEEDS = range(42, 47)
MODES = ('raw', 'private', 'single', 'no_id')
METRICS = ('digit_pct', 'source_speaker_pct', 'seconds')
ROOT = Path('five_seeds')


def read_run(folder, seed, device):
    config = json.loads((folder/'config.json').read_text())
    args = config['args']
    if (args['seed'], args['epochs'], args['probe_epochs'], config['device']) != (seed,20,15,device):
        raise ValueError(f'Unexpected configuration in {folder}')
    with (folder/'results.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [r['mode'] for r in rows] != list(MODES):
        raise ValueError(f'Incomplete results in {folder}')
    result = {}
    for row in rows:
        values = tuple(float(row[k]) for k in METRICS)
        if not all(math.isfinite(v) and v >= 0 for v in values) or max(values[:2]) > 100:
            raise ValueError(f'Invalid metrics in {folder}')
        result[row['mode']] = values
    return result


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerows(rows)
    tmp.replace(path)


def summarize(root, data):
    if set(data) != set(SEEDS):
        raise ValueError('Five completed seeds required')
    details = [['seed','mode',*METRICS]]
    summary = [['mode','n',*[k+s for k in METRICS for s in ('_mean','_sd')]]]
    for mode in MODES:
        values = [data[s][mode] for s in SEEDS]
        details.extend([s,mode,*data[s][mode]] for s in SEEDS)
        stats = []
        for column in zip(*values):
            stats.extend([round(statistics.mean(column),4),round(statistics.stdev(column),4)])
        summary.append([mode,len(values),*stats])
        print(f'{mode:8} digit {stats[0]:.2f} +/- {stats[1]:.2f}   speaker {stats[2]:.2f} +/- {stats[3]:.2f}')
    write_csv(root/'all_runs.csv',details)
    write_csv(root/'summary.csv',summary)


def main():
    import torch
    if not torch.cuda.is_available():
        sys.exit('CUDA unavailable. Check NVIDIA driver and PyTorch.')
    device = torch.cuda.get_device_name()
    print(device)
    if not Path('features.pt').is_file() or not Path('train.py').is_file():
        sys.exit('Extract both scripts next to train.py and features.pt.')
    ROOT.mkdir(exist_ok=True)
    manifest = ROOT/'manifest.json'
    info = {'device':device,'torch':str(torch.__version__),'seeds':list(SEEDS)}
    for name in ('features.pt','train.py'):
        info[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        sys.exit('Inputs changed. Rename five_seeds to start a separate experiment.')
    manifest.write_text(json.dumps(info,indent=2))
    data = {}
    for i,seed in enumerate(SEEDS,1):
        folder = ROOT/f'seed_{seed}'
        done = folder/'completed.txt'
        print(f'[{i}/5] seed {seed}',flush=True)
        if not done.exists():
            if folder.exists():
                folder.rename(ROOT/f'incomplete_{seed}_{time.time_ns()}')
            subprocess.run([sys.executable,'-u','train.py','--seed',str(seed),
                            '--epochs','20','--probe-epochs','15','--out',str(folder)], check=True)
        else:
            print('Already completed, rechecking results.')
        data[seed] = read_run(folder,seed,device)
        done.write_text('OK')
    summarize(ROOT,data)


if __name__ == '__main__':
    main()
