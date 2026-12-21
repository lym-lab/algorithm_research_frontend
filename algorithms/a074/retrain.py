"""Train in a separate directory to preserve the submitted model and metrics."""
from pathlib import Path
import argparse
import torch
from night import train, ROOT, PILOT
from audio_data import files

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--initial',type=Path,default=PILOT)
    p.add_argument('--out',type=Path,default=Path('runs/retrained'))
    a=p.parse_args()
    if not torch.cuda.is_available():p.error('CUDA required')
    if len(files(ROOT/'training'))!=2000 or len(files(ROOT/'validation'))!=100:p.error('Restore the dataset first')
    if a.out.resolve() in [PILOT.parent.resolve(),Path('runs/night_2000').resolve()]:p.error('Use a new output directory')
    a.out.mkdir(exist_ok=True,parents=True)
    train(ROOT,a.out,a.initial)
