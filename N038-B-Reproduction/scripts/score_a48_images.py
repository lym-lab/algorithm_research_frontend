"""Recover the logo using the verified replay bit counts and cached receiver blocks."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48_data import SEEDS
from n038b.a48_examples import score_cached_images

if __name__=='__main__':
    for seed in SEEDS:
        score_cached_images(seed)
