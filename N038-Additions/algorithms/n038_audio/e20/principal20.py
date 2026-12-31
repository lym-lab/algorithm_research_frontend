"""Additional CSVD coordinate control, not part of frozen A48 or V4."""
from shared import BASE
import train20 as driver
from n038 import principal
def blocks(z,p):
    assert p['domain']=='principal_coordinates_v1'
    f=principal.received_values(z,p)[2]
    return driver.network.pack(principal.coordinates(f.coefficients),p['frame_indices'],p['sites'])
def configure():
    driver.configs.update(principal={},guided_principal={})
    driver.core.embed=principal.embed
    driver.core.get_input=blocks
    driver.received_values=principal.received_values
def task(t):
    configure()
    driver.one(t)
if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('--audio',required=True)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(121,131)))
    a=p.parse_args()
    src='synthetic' if a.audio=='synthetic' else str(Path(a.audio).resolve())
    out=driver.root.parent/'runs'/('synthetic20' if src=='synthetic' else 'project20_'+driver.sha(Path(src).read_bytes())[:12])
    with driver.ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(task,[(s,g,src,out) for s in a.seeds for g in ['principal','guided_principal']]))
