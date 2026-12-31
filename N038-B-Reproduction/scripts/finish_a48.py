"""Finish strict experiments. Wait for existing workers only with --watch."""
from pathlib import Path
import json, csv, time, sys, subprocess, argparse, os
from datetime import datetime
root=Path(__file__).resolve().parents[1]
out=root/'results/a48_exact'
os.chdir(root)
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

def run(script,*args):
    print(datetime.now(),script,*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','scripts/'+script+'.py',*args],check=True)

def ready(pattern,count,complete=False):
    paths=list(out.glob(pattern))
    return len(paths)==count and (not complete or all(json.loads(p.read_text(encoding='utf8')).get('complete') for p in paths))

def wait_for(check,label):
    start=time.monotonic()
    while not check():
        if not watch or time.monotonic()-start>6*3600:
            raise RuntimeError('Incomplete '+label)
        time.sleep(20)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    watch=parser.parse_args().watch
    wait_for(lambda:ready('runs/*/seed*/report.json',100),'training')
    run('summarize_a48_b')
    run('test_frozen_a48','--workers','5')
    for name in ['robustness','extended']:
        wait_for(lambda:ready(name+'/*/seed*.json',40,True),name)
        run('summarize_a48_attacks',*(['--extended'] if name=='extended' else []))
    wait_for(lambda:ready('timing.csv',1),'timing')
    run('capture_environment')
    run('report_a48')
    print('Finished',flush=True)
