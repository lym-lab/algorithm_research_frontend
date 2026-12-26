"""Fine-tune a pinned epoch 14 on its own immutable train/val cache."""
import time, argparse, shutil
from core import *

def summarize(rows):
    stats={}
    for k in ['clean','direct','restored','blend25']:
        good=[sum(i==j for i,j in zip(r['target'],r[k])) for r in rows]
        stats[k]=dict(exact=good.count(10),bits=sum(good),n=len(rows),
                      gained=sum(r[k]==r['target']!=r['direct'] for r in rows),
                      lost=sum(r['direct']==r['target']!=r[k] for r in rows))
        s=stats[k]
        assert s['exact']==sum(r['target']==r['direct'] for r in rows)+s['gained']-s['lost']
    return stats

def rank(s):
    return (s['blend25']['exact'],s['blend25']['bits'])

def save(data,path):
    tmp=path.with_suffix('.part')
    torch.save(data,tmp)
    tmp.replace(path)

def run():
    start=time.monotonic()
    ap=argparse.ArgumentParser()
    ap.add_argument('codec',choices=['dac','encodec'])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--minutes',type=float,required=True)
    ap.add_argument('--epochs',type=int,choices=range(1,7),default=1)
    ap.add_argument('--arm',choices=['l1','joint'],required=True)
    ap.set_defaults(lr=1e-5,accum=32,hard=0.)
    ap.add_argument('--local-check',action='store_true')
    a=ap.parse_args()
    a.weight=0.02 if a.arm=='joint' else 0.0
    if not (0<a.minutes<=360 and 0<=a.weight<=1 and 0<=a.hard<=1 and 0<a.lr<=1e-4 and min(a.accum,a.epochs)>0):
        ap.error('invalid time, loss or training parameters')
    out=a.out.resolve()/('fixture' if a.local_check else 'full')/a.codec/a.arm
    cache=ROOT/'full10'/a.codec
    if out==ROOT or ROOT in out.parents: raise ValueError('run outside model directory')
    out.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(out).free<4000000000:raise OSError('need 4 GB free')
    device='cpu' if a.local_check else 'cuda'
    torch.manual_seed(1218)
    model,t,p,sha=setup(a.codec,device)
    spec={k:v for k,v in vars(a).items() if k not in ['out','minutes','epochs']}
    spec.update(source=sha,base_epoch=14,optimizer="AdamW-reset",seed=1218,code=[digest(HERE/n) for n in ['core.py','train.py','full_weights.py','full_model.py','models.py','backends.py','protocol.py','index.json']])
    manifest=out/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_bytes())!=spec:raise ValueError('changed config: choose a fresh output')
    else:
        if any(out.iterdir()):raise ValueError('nonempty folder')
        manifest.write_text(json.dumps(spec,indent=2))
    def log(event,**kw):
        row=json.dumps(dict(event=event,arm=a.arm,codec=a.codec,total_epoch=14+kw['epoch'] if 'epoch' in kw else None,seconds=round(time.monotonic()-start,2),**kw))
        print(row,flush=True)
        with (out/'events.jsonl').open('a') as fp:print(row,file=fp,flush=True)
    files={s:[n for n,_ in p['files'][s]] for s in ('train','val')}
    names=sum(files.values(),[])
    if len(set(names))!=11790 or len({h for items in p['files'].values() for _,h in items})!=11790:
        raise ValueError('split overlap')
    if a.local_check:
        files={'train':['LJ001-0001.wav'],'val':['LJ001-0016.wav']}
        pairs={n:real_pair(t,p,HERE.parent/'paper/fig2_check_data'/s/n,s) for s in files for n in files[s]}
    else:
        if json.loads((cache/'plan.json').read_bytes())!=p:raise ValueError('cache identity')
        for n in names:
            if not (cache/(n+'.pt')).is_file():raise FileNotFoundError(n)
    @torch.no_grad()
    def pair(n):
        if a.local_check:return pairs[n]
        x,y,bits=torch.load(cache/(n+'.pt'),map_location='cpu',weights_only=True)
        if not torch.equal(bits,message(p,n)) or x.shape!=y.shape or x.shape!=(1,1,b.SAMPLES):
            raise ValueError(n)
        return t.magnitude(x.to(device)),t.magnitude(y.to(device)),bits.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    ck=out/'resume.pt'
    epoch,offset,best,stale=0,0,(-1,-1),0
    if ck.exists():
        q=torch.load(ck,map_location='cpu',weights_only=True)
        if q['spec']!=spec:raise ValueError('checkpoint mismatch')
        model.load_state_dict(q['model'])
        opt.load_state_dict(q['opt'])
        epoch,offset,best,stale=q['epoch'],q['offset'],q['best'],q['stale']
        del q
    def checkpoint():
        save(dict(spec=spec,epoch=epoch,offset=offset,best=best,stale=stale,
                  model=model.state_dict(),opt=opt.state_dict()),ck)
    def guard():
        if time.monotonic()-start>=60*a.minutes:
            checkpoint()
            log('time_limit',epoch=epoch,offset=offset)
            raise SystemExit(0)
    log('start',epoch=epoch,offset=offset,minutes=a.minutes)
    while epoch<=a.epochs:
        if epoch:
            model.train()
            order=files['train'].copy()
            random.Random(p['seed']+14+epoch).shuffle(order)
            for i in range(offset,len(order),a.accum):
                chunk=order[i:i+a.accum]
                opt.zero_grad(set_to_none=True)
                sums=[0.,0.,0.]
                for name in chunk:
                    guard()
                    losses=objective(model,t,*pair(name),a.weight,a.hard)
                    if not torch.isfinite(losses[0]):raise FloatingPointError(name)
                    (losses[0]/len(chunk)).backward()
                    sums=[s+float(v.detach())/len(chunk) for s,v in zip(sums,losses)]
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                offset=i+len(chunk)
                log('update',epoch=epoch,offset=offset,total=sums[0],l1=sums[1],decode=sums[2],grad=float(norm))
                if offset%1024==0 or offset==len(order):checkpoint()
        model.eval()
        rows=[]
        for name in files['val']:
            guard()
            rows.append(dict(name=name,**assess(model,t,*pair(name))))
        stats=summarize(rows)
        if not epoch and not a.local_check:
            baseline(a.codec,rows)
        tmp=out/'validation.tmp'
        tmp.write_text(json.dumps(dict(epoch=epoch,total_epoch=14+epoch,spec=spec,stats=stats,rows=rows)))
        tmp.replace(out/f'val-{epoch}.json')
        log('validation',epoch=epoch,stats=stats)
        if rank(stats)>best:
            best=rank(stats)
            stale=0
            save(dict(model=model.state_dict(),spec=spec,epoch=epoch,metric=best),out/'candidate.pt')
        else:stale+=1
        epoch+=1
        offset=0
        checkpoint()
    log('finished',best=best,stale=stale)

if __name__=='__main__':run()
