"""Project extension. The CSVD switch refines an existing GFEVO anchor using only input audio.
No change to the payload, number of carriers, signal strength, receiver or training rule.
Off: original raw_coefficient_matrix. On: spectral frame selection before the same coefficient writer.
"""
from shared import BASE
import train20 as t
import numpy as np
from n038.paper_frontend import correlation_svd
from dataclasses import replace
from pathlib import Path
import time,json,argparse
from concurrent.futures import ProcessPoolExecutor
from queue20 import worker
base_space=t.space
GROUP='csvd_select'
OFF='raw_coefficient_matrix'
def refine(frontend,loc):
    ii=frontend.active_frames
    c=frontend.coefficients[ii]
    sig=correlation_svd(c).singular_values / np.sqrt(c.shape[-1])
    assert sig.shape==(len(ii),2)
    floor=64/32768.
    # Squared dominant amplitude estimates embedding cost. Penalize the weaker
    # component to favor frames with a stable dominant direction.
    cost=np.log(np.maximum(sig[:,0]**2+4*sig[:,1]**2,floor**2))
    # Reject near-silence when enough nonsilent frames are available.
    cost=cost+32*(sig[:,0]<floor)
    n=len(loc.frame_indices)
    dist=(np.maximum(0,loc.frame_indices[0]-ii)+np.maximum(0,ii-loc.frame_indices[-1]))/n
    selected=np.sort(ii[np.argsort(cost+dist,kind='stable')[:n]])
    assert len(np.unique(selected))==n
    return replace(loc,frame_indices=selected)
def adapted(x,opts):
    sp=base_space(x,opts)
    decode=sp.decode
    sp.decode=lambda pos:refine(sp.frontend,decode(pos))
    return sp
def one(args):
    s,src,out=args
    t.space=base_space
    d=out/GROUP/str(s);d.mkdir(parents=True,exist_ok=True)
    cold=out/OFF/str(s)/'position.json'
    if cold.exists():a=json.loads(cold.read_bytes())
    else:
        key=int(np.random.default_rng(7200+s).integers(1,65521))
        pos,n,u=t.choose(t.dataset(src)['train'][0],s,key,OFF)
        a=dict(position=pos.tolist(),calls=n,unique=u)
    a.update(anchor=OFF,selection='csvd_spectral_cost_v1',floor_lsb=64,weak_energy_weight=4)
    if (d/'position.json').exists():assert json.loads((d/'position.json').read_bytes())==a
    else:t.write(d/'position.json',a)
    t.space=adapted
    t.configs[GROUP]=t.configs[OFF].copy()
    return worker((s,GROUP,src,out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--seeds',type=int,nargs='+',default=[129,127,121,122,123,124,125,126,128,130])
    p.add_argument('--audio',default='N038_audio20.zip')
    a=p.parse_args()
    src=str(Path(a.audio).resolve());out=t.root.parent/'runs'/('project20_'+t.sha(Path(src).read_bytes())[:12])
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(one,[(s,src,out) for s in a.seeds]):print(r,flush=True)
