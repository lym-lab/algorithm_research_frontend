import argparse, hashlib, json, time, random
from pathlib import Path
import torch
import torch.nn.functional as F
from audio import bitstring, load
from audio_data import read, segment, message
from test100_eval import change, root, weights, seed, pairs, out
import sync_frame as sf


def shift(x, k):
    if not k: return x
    return F.pad(x[..., :-k], (k,0)) if k>0 else F.pad(x[..., -k:], (0,-k))


def attacks(y, i, full):
    r = random.Random(740000+i)
    yield "clean", y, 0
    for key,k in [('shift16',16000),('shift32',32000),('random+',r.randint(1,64000)),('random-',-r.randint(1,64000))]:
        yield key, shift(y,k), k
    # Extra non-silent prefix, no zero boundary needed.
    k = 23157
    yield 'intro', torch.cat((y[..., -k:].flip(-1), y[..., :-k]),-1), k
    if full:
        # Same CUDA random draw order as test100_eval for the noise attacks.
        change(y,'AWGN15')
        awgn = change(y,'AWGN20')
        from test100_eval import ops
        for a in ops:
            z = awgn if a=='AWGN20' else change(y,a)
            for b in ops:
                v = change(z,b)
                if 'shift32' in (a,b):
                    yield a+'+'+b, v, 32000*((a=='shift32')+(b=='shift32'))


@torch.inference_mode()
def run(split,limit):
    torch.set_num_threads(4)
    net,n=load(weights,'cuda')
    assert n==sf.N
    meta=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    rows=sorted((r for r in meta if r['split']==split),key=lambda r:r['track'])
    assert len(rows)==100
    for field in ('artist_id','track','sha256'):
        assert not {r[field] for r in rows} & {r[field] for r in meta if r['split']!=split}
    prior={r['track']:r for r in map(json.loads,(out/'predictions.jsonl').read_text().splitlines())}
    folder=Path('runs/sync100')
    folder.mkdir(exist_ok=True,parents=True)
    tag=split if not limit else 'dev_'+split
    model_id=hashlib.sha256(weights.read_bytes()).hexdigest()
    assert model_id==json.loads((out/'config.json').read_text())['model']
    cfg=dict(model=model_id,guard=sf.GUARD,width=sf.WIDTH,gain=sf.GAIN,seed=seed,split=split)
    (folder/(tag+'.json')).write_text(json.dumps(cfg,indent=2))
    start=time.monotonic()
    errors={}
    with (folder/(tag+'.jsonl')).open('w') as f:
        for i,row in enumerate(rows[:limit]):
            path=root/split/(row['track']+'.mp3')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            torch.manual_seed(seed+i)
            x=segment(read(path),n).cuda()
            m=message(1,'cpu').cuda()
            old=prior.get(row['track'])
            msg=bitstring(m)
            if old: assert old['msg']==msg
            record=dict(track=row['track'],msg=msg)
            for method,y in [('base',net.embed(x,m).clamp(-1,1)),('sync',sf.embed(net,x,m))]:
                torch.manual_seed(seed+i)
                result={}
                record[method+'_snr']=float(20*torch.log10(x.norm()/(x-y).norm()))
                for key,z,k in attacks(y,i,not limit):
                    pred,lag=sf.extract(net,z) if method=='sync' else (net.extract(z),None)
                    assert torch.isfinite(pred).all()
                    bits=bitstring(pred)
                    if method=='base' and old and key in old['bits']:
                        assert old['bits'][key]==bits, (i,key)
                    result[key]=dict(bits=bits,lag=lag,truth=k)
                    if method=='sync':
                        e=errors.setdefault(key,[0,0,0])
                        wrong=sum(a!=b for a,b in zip(bits,msg))
                        e[0]+=wrong
                        e[1]+=int(wrong>0)
                        e[2]+=int(k!=lag)
                record[method]=result
            print(json.dumps(record),file=f,flush=True)
            if (i+1)%10==0: print(i+1,round(time.monotonic()-start,1),errors,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['test','validation'])
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    run(args.split,args.limit)
