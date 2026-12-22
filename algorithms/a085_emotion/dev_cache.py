"""Cache only validation features. No labels, no enrollment or final-test audio."""
import torch
import time
import numpy as np
from pathlib import Path
from experiment import read,wave
import soundfile as sf

ROOT=Path('runs/dev')
CACHE=ROOT/'features'
def setup():
    torch.set_num_threads(4)
    torch._C._jit_set_autocast_mode(False)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
def extract(sa,x):
    f0,bn,spk=sa.extract_features(x,'6081')
    pitch=torch.nn.functional.interpolate(sa.f0_norm(f0).unsqueeze(1),size=bn.size(-1),mode='nearest')
    assert bn.shape[:2]==(1,256) and torch.isfinite(bn).all() and torch.isfinite(pitch).all()
    return bn,pitch,spk.float()

@torch.no_grad()
def run():
    CACHE.mkdir(exist_ok=True,parents=True)
    ids=read('dev')
    assert len(ids)==112 and len(set(ids))==112
    sa=torch.jit.load('models/sa.jit',map_location='cpu').eval()
    start=time.perf_counter()
    for i,uid in enumerate(ids):
        dest=CACHE/(uid+'.npz')
        if dest.exists(): continue
        x,sr=sf.read('data/audio/'+uid+'.wav',dtype='float32')
        assert sr==16000
        x=torch.tensor(x)[None,:]
        bn,pitch,spk=extract(sa,.85*x/x.abs().amax().clamp_min(1e-5))
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f: np.savez(f,bn=bn.numpy(),f0=pitch.numpy(),idvec=spk.numpy())
        tmp.replace(dest)
        if i%10==0 or i==len(ids)-1: print(i+1,len(ids),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    setup()
    with torch.jit.optimized_execution(False): run()
