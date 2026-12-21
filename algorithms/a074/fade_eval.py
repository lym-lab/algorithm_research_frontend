import torch,json,hashlib,sys,time
from pathlib import Path
from audio import load,bitstring
from audio_data import read,segment,message
from test100_eval import weights,root,seed,change,out
import fade_frame as ff
import sync_frame as sf
from sync_eval import shift
folder=Path('runs/fade100')
keys=['clean','linear','quarter','log','half','exp','shift16','shift32','shift32+linear','linear+shift32','left+linear']

def attack(y,k,fade,order):
    if order=='first': return shift(change(y,fade) if fade!='clean' else y,k)
    z=shift(y,k)
    return change(z,fade) if fade!='clean' else z

def cases(y):
    yield 'clean',y
    for name in ff.PROFILES: yield name,change(y,name)
    yield 'shift16',shift(y,16000)
    yield 'shift32',shift(y,32000)
    yield 'shift32+linear',attack(y,32000,'linear','last')
    yield 'linear+shift32',attack(y,32000,'linear','first')
    yield 'left+linear',attack(y,-37691,'linear','last')

@torch.inference_mode()
def run(split,limit):
    torch.set_num_threads(4)
    net,n=load(weights,'cuda')
    assert n==sf.N
    rows=sorted([r for r in json.loads((root/'manifest.json').read_text(encoding='utf8')) if r['split']==split],key=lambda r:r['track'])
    assert len(rows)==100
    prev=[json.loads(s) for s in Path('runs/sync100',split+'.jsonl').read_text(encoding='utf8').splitlines()]
    cfg=json.loads((out/'config.json').read_text(encoding='utf8'))
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==cfg['model']
    folder.mkdir(exist_ok=True)
    tag='dev' if limit else split
    stats={k:[0,0,0,0] for k in keys}
    start=time.monotonic()
    with (folder/(tag+'.jsonl')).open('w') as f:
        for i,r in enumerate(rows[:limit]):
            path=root/split/(r['track']+'.mp3')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
            x=segment(read(path),n).cuda()
            torch.manual_seed(seed+i)
            m=message(1,'cpu').cuda()
            msg=bitstring(m)
            assert prev[i]['msg']==msg and prev[i]['track']==r['track']
            record=dict(track=r['track'],msg=msg,base={},sync={},combined={},details={})
            y=sf.embed(net,x,m)
            for key,z in cases(y):
                pred,lag,profile=ff.extract(net,z)
                assert torch.isfinite(pred).all()
                record['details'][key]=[lag,profile]
                record['combined'][key]=bitstring(pred)
                if key in prev[i]['sync']:
                    record['sync'][key]=prev[i]['sync'][key]['bits']
                    assert lag==prev[i]['sync'][key]['lag']
                else: record['sync'][key]=bitstring(sf.extract(net,z)[0])
                for j,method in enumerate(['sync','combined']):
                    err=sum(a!=b for a,b in zip(msg,record[method][key],strict=True))
                    stats[key][2*j]+=err
                    stats[key][2*j+1]+=int(err>0)
            if not limit:
                for key,z in cases(net.embed(x,m).clamp(-1,1)):
                    record['base'][key]=bitstring(net.extract(z))
                    if key in prev[i]['base']: assert record['base'][key]==prev[i]['base'][key]['bits']
            print(json.dumps(record),file=f,flush=True)
            if (i+1)%20==0: print(split,i+1,round(time.monotonic()-start),stats,flush=True)

if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
