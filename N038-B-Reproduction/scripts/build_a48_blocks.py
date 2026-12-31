"""Generate per-seed A48 blocks and replay the supplied frozen receiver."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48_data import SEEDS
from n038b.a48_examples import build_samples

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    p.add_argument('--workers', type=int, default=4)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for complete in (False,True):
            jobs=[pool.submit(build_samples,s,complete) for s in dict.fromkeys(args.seeds)]
            for job in jobs:
                job.result()
