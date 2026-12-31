"""A48 20-epoch runs. Separate folders for actual and synthetic audio. No original test files read."""
from shared import BASE
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,csv,json,time,hashlib,io,zipfile,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.io import wavfile
import numpy as np
import core,network,a_cpu,guided
from curve import encode,decode
from n038.relational_embedding import received_values
from n038.optimization import search
root=Path(__file__).resolve().parent
configs={'main':{},'rectangular_nonoverlap':dict(hop=1024,window_mode='rectangular'),'raw_sample_pairs':dict(decompose=False),'raw_coefficient_matrix':dict(use_csvd=False),'fixed_midpoint':{},'energy_guided':{}}
def sha(b):return hashlib.sha256(b).hexdigest()
def write(path,data):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(path)
def wave(b):
 sr,x=wavfile.read(io.BytesIO(b));assert sr==16000 and x.ndim==1 and x.dtype==np.int16
 return x.astype(float)/32768
def dataset(src):
 data={s:[] for s in ['train','validation','evaluation']}
 if src=='synthetic':
  for r in csv.DictReader((root/'manifest.csv').open(encoding='utf-8-sig')):
   i=int(r['id']);b=(root/f'audio/{i:02d}.wav').read_bytes();assert sha(b)==r['sha256']
   data[r['split']].append((wave(b),r['split'],f'flite-{i:02d}',0))
 else:
  read=lambda s:json.loads((root.parent/'data'/'metadata'/s).read_text(encoding='utf-8-sig'))
  files={r['sample_id']:r for r in read('prepared_audio_manifest.json')['files']}
  with zipfile.ZipFile(src) as z:
   hashes=json.loads(z.read('checks.json'))
   for r in read('partitions_v1.json')['records']:
    s=r['split'];sid=r['sample_id']
    if s not in ['train','validation']:continue
    file=f'{s}/{sid}.wav';b=z.read(file);assert sha(b)==hashes[file]
    x=wave(b)
    if s=='train':
     assert len(x)==64000;data[s].append((x,s,sid,960000))
    else:
     assert sha(b)==files[sid]['prepared_sha256']
     data[s].append((x[2080000:2144000],s,sid,2080000))
     for start in range(0,len(x),64000):
      end=len(x) if len(x)-start<128000 else start+64000
      data['evaluation'].append((x[start:end],s,sid,start))
      if end==len(x):break
 assert list(map(len,data.values()))==[29,6,6 if src=='synthetic' else 344]
 return data
def message(rec,seed,key):
 x,split,sid,start=rec
 nonce=int.from_bytes(hashlib.sha256(f"{seed}|{split}|{sid}|{start}".encode()).digest()[:16],'little')
 rng=np.random.default_rng(nonce);image=rng.integers(0,2,(16,16),dtype=np.uint8)
 return image,encode(image,key,rng)
def space(x,opts):return core.space(x,1024,**{k:v for k,v in opts.items() if k!='use_csvd'})
def choose(rec,seed,key,group):
 if group=='fixed_midpoint':return np.zeros(10),0,0
 opts=configs[group];x=rec[0];_,b=message(rec,seed,key)
 s=space(x,opts);cache={}
 def f(p):
  loc=s.decode(p);k=(int(loc.frame_indices[0]),int(loc.sites[0]))
  if k not in cache:
   z,a=core.send(x,b,1024,loc,**opts);l,r,_=received_values(z,a)
   err=int(((abs(l)>=abs(r)).ravel()!=b).sum());mse=float(np.mean((z-x)**2))
   cache[k]=(err+.25*mse/(1.e-5+mse))/1024
  return cache[k]
 if group in ('energy_guided','guided_principal'):r=guided.guided(f,s,1.,.5,seed)
 else:r=search(f,population=40,max_evaluations=350,seed=seed)
 assert r.evaluations==350
 return r.position,r.evaluations,len(cache)
def example(rec,seed,key,group,pos):
 opts=configs[group];x=rec[0];img,b=message(rec,seed,key)
 loc=space(x,opts).decode(pos);z,meta=core.send(x,b,1024,loc,**opts)
 return core.get_input(z,meta),b.astype('f').reshape(32,32),img,float(np.mean((z-x)**2))
def weights(path,w):
 t=path.with_suffix('.part')
 with t.open('wb') as f:np.savez(f,*w)
 t.replace(path)
def load(path):
 with np.load(path,allow_pickle=False) as w:return [w[k] for k in w.files]
def one(task):
 seed,group,src,out=task
 folder=Path(out)/group/str(seed);folder.mkdir(exist_ok=True,parents=True)
 result=folder/'result.json';hfile=folder/'history.json'
 if result.exists():return
 data=dataset(src);key=int(np.random.default_rng(7200+seed).integers(1,65521));t=time.time()
 posfile=folder/'position.json'
 if posfile.exists():pos=np.array(json.loads(posfile.read_text())['position'])
 else:
  pos,n,u=choose(data['train'][0],seed,key,group)
  write(posfile,dict(position=pos.tolist(),calls=n,unique=u))
 def pack(split):
  items=[example(r,seed,key,group,pos) for r in data[split]]
  return np.concatenate([j[0] for j in items]),np.concatenate([j[1] for j in items])
 x,y=pack('train');xv,yv=pack('validation')
 print('ready',seed,group,round(time.time()-t,1),flush=True)
 rng=np.random.default_rng(seed+1057);p=network.init(seed);hist=[]
 if hfile.exists():
  info=json.loads(hfile.read_text());hist=info['history'];rng.bit_generator.state=info['rng'];p=load(folder/f'e{len(hist):02d}.npz')
 for epoch in range(len(hist)+1,21):
  start=time.time();order=rng.permutation(len(y))
  for j in range(0,len(order),32):
   idx=order[j:j+32];p=a_cpu.bounded_update(p,x[idx],y[idx],rng,a_cpu.predict)
  pr=a_cpu.predict(xv,p);mse=network.masked_mse(pr,yv);assert np.isfinite(mse)
  hist.append(dict(epoch=epoch,mse=mse,errors=int(np.sum((pr>=.5)!=yv)),bits=int(yv.size),seconds=time.time()-start))
  weights(folder/f'e{epoch:02d}.npz',p)
  write(hfile,dict(history=hist,rng=rng.bit_generator.state))
  if epoch in (1,5,10,15,20):print('train',seed,group,hist[-1],flush=True)
 take=[20]
 models={e:load(folder/f'e{e:02d}.npz') for e in take}
 detail=[]
 for rec in data['evaluation']:
  blocks,labels,img,mse=example(rec,seed,key,group,pos)
  for e,w in models.items():
   bits=(a_cpu.predict(blocks,w).reshape(-1)>=.5).astype('u1')
   err=int(np.count_nonzero(bits!=labels.ravel()))
   try:exact=int(np.array_equal(decode(bits,key),img))
   except ValueError:exact=0
   detail.append(dict(epoch=e,id=rec[2],start=rec[3],errors=err,bits=1024,exact=exact,mse=mse))
 write(result,dict(scope='synthetic' if src=='synthetic' else 'project_validation',group=group,seed=seed,epochs=len(hist),selection='fixed_epoch_20',details=detail))
 print('done',seed,group,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--audio',required=True);parser.add_argument('--jobs',type=int,default=4);parser.add_argument('--seeds',nargs='+',type=int,default=list(range(121,131)));parser.add_argument('--groups',nargs='+',choices=list(configs),default=list(configs))
 a=parser.parse_args();src='synthetic' if a.audio=='synthetic' else str(Path(a.audio).resolve())
 out=root.parent/'runs'/('synthetic20' if src=='synthetic' else 'project20_'+sha(Path(src).read_bytes())[:12])
 tasks=[(seed,g,src,out) for seed in a.seeds for g in a.groups]
 with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(one,tasks))
