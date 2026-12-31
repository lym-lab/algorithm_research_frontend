"""Eight model families by ten paired seeds. Each job compares a_cpu with network.predict."""
from shared import BASE
import train20 as t
import principal20, json, time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from n038 import relational_embedding as original
import numpy as np
base_blocks=t.core.get_input
plain=t.network.predict
def set_group(g):
 if g in ('principal','guided_principal'):principal20.configure()
 else:
  t.core.embed=original.embed
  t.core.get_input=base_blocks
  t.received_values=original.received_values
def worker(task):
 s,g,src,out=task
 base=out/g/str(s)
 if (base/'result.json').exists():return (s,g,'cached')
 set_group(g)
 t.one((s,g,src,out))
 p=t.load(base/'e20.npz')
 data=t.dataset(src)['evaluation']
 pos=np.array(json.loads((base/'position.json').read_text())['position'])
 key=int(np.random.default_rng(7200+s).integers(1,65521))
 ncheck=0
 for j in (0,110,205,343):
  x=t.example(data[j],s,key,g,pos)[0]
  y=plain(x,p);z=t.a_cpu.predict(x,p)
  np.testing.assert_allclose(y,z,rtol=1e-5,atol=1e-6)
  np.testing.assert_array_equal(y>=.5,z>=.5)
  ncheck+=y.size
 t.write(base/'kernel.json',dict(engine='a_cpu',checked_probabilities=ncheck))
 return (s,g,'ok')
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--audio',type=Path,default=Path('N038_audio20.zip'))
 a.add_argument('--jobs',type=int,default=4)
 a.add_argument('--pending',action='store_true',help='Exclude separately launched 121 and 129 standard groups.')
 a.add_argument('--initial-workers',type=int,default=0)
 q=a.parse_args()
 src=str(q.audio.resolve());out=t.root.parent/'runs'/('project20_'+t.sha(Path(src).read_bytes())[:12])
 groups=['main','raw_coefficient_matrix','fixed_midpoint','rectangular_nonoverlap','raw_sample_pairs','energy_guided','principal','guided_principal']
 tasks=[(s,g,src,out) for g in groups for s in [129,121,122,123,124,125,126,127,128,130] if not (q.pending and g in groups[:6] and s in (129,121))]
 if q.pending:
  tasks.sort(key=lambda a:0 if a[1]=='main' else 1 if a[0] in (129,121) else 2)
 tasks=[u for u in tasks if not (out/u[1]/str(u[0])/'result.json').exists()]
 fails=[]
 with ProcessPoolExecutor(q.jobs) as pool:
  pending=[]
  while tasks or pending:
   active=0
   if q.initial_workers:
    def finished(g,s):return int((out/g/str(s)/'result.json').exists())
    active=sum(1-finished(g,s) for g in ('main','raw_coefficient_matrix','energy_guided') for s in (121,129))
    active+=sum(1-finished(g,121) for g in ('fixed_midpoint','rectangular_nonoverlap','raw_sample_pairs'))
   while tasks and len(pending)<max(0,q.jobs-active):
    run=tasks.pop(0)
    print('start',run[:2],flush=True)
    pending.append(pool.submit(worker,run))
   for u in pending[:]:
    if u.done():
     try:print(u.result(),flush=True)
     except Exception as exc:
      import traceback;traceback.print_exc();fails.append(str(exc))
     pending.remove(u)
   if tasks or pending:time.sleep(2)
 if fails:raise RuntimeError(fails)
if __name__=='__main__':main()
