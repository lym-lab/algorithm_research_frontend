"""Read-only inference and resumable export. No training or cloud control."""
from pathlib import Path
import time,sys,os,hashlib,random,json,argparse,shutil
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def require(ok,why):
 if not ok:raise ValueError(why)
def msg(n):
 g=random.Random('1218/'+n);return ''.join(str(g.randrange(2)) for _ in range(10))
def metric(records,k):
 n=len(records);hits=[sum(x==y for x,y in zip(r['expected'],r['decoded'][k])) for r in records]
 gained=sum(r['decoded'][k]==r['expected']!=r['decoded']['direct'] for r in records)
 lost=sum(r['decoded']['direct']==r['expected']!=r['decoded'][k] for r in records)
 return dict(n=n,exact=hits.count(10),exact_pct=100*hits.count(10)/n,bit_pct=10*sum(hits)/n,gained=gained,lost=lost)
def verify(r,name,ref,keys):
 require(r['name']==name and r['expected']==msg(name),'sample mismatch '+name)
 z=r['decoded']
 require(set(z)==set(keys) and all(len(v)==10 and set(v)<=set('01') for v in z.values()),'bits')
 require([z['clean'],z['direct']]==ref[name],'baseline drift '+name)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('codec',choices=['dac','encodec']);ap.add_argument('--root',type=Path,required=True)
 ap.add_argument('--runs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--minutes',type=int,choices=range(1,106),default=85)
 ap.add_argument('--execute',action='store_true')
 a=ap.parse_args();c=a.codec;root=a.root.resolve();runs=a.runs.resolve();out=a.out.resolve()/c
 end=time.monotonic()+60*a.minutes
 def limit():
  if time.monotonic()>=end:raise TimeoutError('session limit; resume from saved rows')
 for src in (root,runs):require(src!=out and src not in out.parents,'use separate export root')
 names=read(HERE/'holdout.json')['test'];lock=read(HERE/'lock.json')[c]
 require(len(names)==len(set(names))==1310 and set(names)==set(lock['baseline']),'test manifest')
 base=root/'full10';plan=read(base/c/'plan.json')
 require(plan['codec']==c and plan['bits']==10 and plan['seed']==1218,'plan')
 require(len(set(names+[n for group in plan['files'].values() for n,h in group]))==13100,'overlap')
 for n in names:require(Path(n).name==n and (base/'wav'/n).is_file(),n)
 wm=base/'timbre-jan.pth.tar';dac=root/'ljspeech-500/dac.pth'
 codecfile=dac if c=='dac' else root/'assets/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th'
 require(sha(wm)==lock['wm'] and sha(codecfile)==lock['codec_sha'],'assets mismatch')
 for n,h in lock['hashes'].items():require(sha(runs/n)==h,n)
 print('verified',c,lock['candidates'],flush=True)
 if not a.execute:return
 import torch
 os.environ['TORCH_HOME']=str(root/'assets/torch')
 torch.set_num_threads(2)
 from full_model import Fig2
 import backends as b
 require(torch.cuda.is_available(),'CUDA required')
 out.mkdir(parents=True,exist_ok=True)
 require(shutil.disk_usage(out).free>1900000000,'insufficient free space')
 spec=dict(codec=c,sources=lock['hashes'],script=sha(Path(__file__)),manifest=sha(HERE/'lock.json'),epochs={})
 models={}
 for arm in ['l1','joint']:
  for kind in ['resume','candidate']:
   limit()
   src=runs/'full'/c/arm/(kind+'.pt')
   q=torch.load(src,map_location='cpu',weights_only=True)
   epoch=14+q['epoch']-int(kind=='resume')
   s=q['spec']
   require(s['arm']==arm and s['codec']==c and s['base_epoch']==14 and not s['local_check'] and s['weight']==(0 if arm=='l1' else .02),'spec')
   require(epoch==(20 if kind=='resume' else lock['candidates'][arm]),'epoch mismatch')
   if kind=='resume':require(q['offset']==0,'incomplete epoch')
   key=arm+'_'+str(epoch);spec['epochs'][key]=epoch
   m=Fig2((64,128,256)+(512,)*6,3);m.load_state_dict(q['model'],strict=True)
   models[key]=m.cuda().eval()
   dest=out/(key+'.pt')
   if not dest.exists():
    tmp=dest.with_suffix('.part');torch.save(dict(model=q['model'],epoch=epoch,spec=s),tmp);tmp.replace(dest)
   v=torch.load(dest,map_location='cpu',weights_only=True)
   require(v['spec']==s and v['epoch']==epoch and all(torch.equal(v['model'][k],t) for k,t in q['model'].items()),'export mismatch')
   del v,q
 meta=out/'manifest.json'
 if meta.exists():require(read(meta)==spec,'run changed')
 else:meta.write_text(json.dumps(spec,indent=2))
 rows=out/'rows';rows.mkdir(exist_ok=True)
 t=b.Timbre(root/'timbre-min',wm,'cuda',num_bits=10)
 compress=b.load_codec(c,'cuda',dac)
 def decode(x):return ''.join(str(int(i)) for i in t._hard_bits(t.decode_magnitude(x)).flatten().tolist())
 keys=['clean','direct']+[k+suffix for k in models for suffix in ('_pure','_mix25')]
 result=[]
 with torch.inference_mode():
  for i,n in enumerate(names,1):
   limit();f=rows/(n+'.json')
   if not f.exists():
    bits=torch.tensor([[int(x) for x in msg(n)]],device='cuda')
    y=t.embed(b.load_audio(base/'wav'/n).cuda(),bits);x=t.magnitude(compress(y))
    z=dict(clean=decode(t.magnitude(y)),direct=decode(x))
    for key,m in models.items():
     r=t.restore_magnitude(x,m);z[key+'_pure']=decode(r);z[key+'_mix25']=decode(torch.lerp(x,r,.25))
    row=dict(name=n,expected=msg(n),decoded=z);verify(row,n,lock['baseline'],keys)
    tmp=f.with_suffix('.part');tmp.write_text(json.dumps(row));tmp.replace(f)
   row=read(f);verify(row,n,lock['baseline'],keys);result.append(row)
   if i%50==0:print(i,flush=True)
 (out/'held.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
 (out/'summary.json').write_text(json.dumps({k:metric(result,k) for k in keys},indent=2))
 files=[*sorted(out.glob('*.pt')),meta,out/'held.jsonl',out/'summary.json']
 (out/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in files))
 print('verified 1310',flush=True)
if __name__=='__main__':main()
