"""Paired short-video soundtrack experiments. No training or tuning."""
import io, json, hashlib, time
from pathlib import Path
import torch
import soundfile as sf
import sync_frame as sync
import fade_frame as fade
from audio import load, bitstring
from audio_data import read, message
from model import RATE
from test100_eval import weights, root, seed

OUT=Path('runs/edit100')
N=sync.N
LEVEL={96:.75,128:.65,192:.4}


def export(x,kbps):
    buf=io.BytesIO()
    sf.write(buf,x.cpu().flatten().numpy(),RATE,format='MP3',
             bitrate_mode='CONSTANT',compression_level=LEVEL[kbps])
    raw=buf.getvalue()
    assert raw[:2]==b'\xff\xfb' and raw[2]>>4=={96:7,128:9,192:11}[kbps]
    assert abs(len(raw)*8*RATE/N/1000-kbps)<kbps*.02
    z=read(io.BytesIO(raw)).to(x.device)
    assert z.shape==x.shape
    return z


def variants(y,intro):
    a=y[...,:N]
    yield 'clean',a,0
    for k in (22050,55125,88200):
        yield 'cut'+str(k),y[...,k:k+N],-k
    yield 'intro',torch.cat([intro,a[...,:N-RATE]],-1),RATE
    yield 'gain',a*.25,0
    for rate in LEVEL:
        yield 'mp3_'+str(rate),export(a,rate),0
    # Remove 0.5 s of the original. Insert a 1 s intro. Mix down and
    # fade only the outer 0.4 s, unlike the previous full-frame fades.
    clip=torch.cat([intro,a[...,22050:N-22050]],-1)*.25
    ramp=torch.linspace(0,1,17640,device=y.device)
    clip[...,:17640]*=ramp
    clip[...,-17640:]*=ramp.flip(0)
    yield 'edit',clip,22050
    yield 'edit_mp3',export(clip,128),22050


def track(row):
    p=root/row['split']/(row['track']+'.mp3')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    return read(p).cuda()


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    net,n=load(weights,'cuda')
    assert n==N
    rows=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    def split(name):
        return sorted([r for r in rows if r['split']==name],key=lambda r:r['track'])
    test,val=split('test'),split('validation')
    assert len(test)==len(val)==100
    for field in ('artist_id','track','sha256'):
        assert not {r[field] for r in test}&{r[field] for r in rows if r['split']!='test'}
    prior=[json.loads(s) for s in Path('runs/fade100/test.jsonl').read_text().splitlines()]
    model=hashlib.sha256(weights.read_bytes()).hexdigest()
    assert model==json.loads(Path('runs/test100/config.json').read_text())['model']
    OUT.mkdir(exist_ok=True)
    cfg=dict(seed=seed,model=model,soundfile=sf.__version__,libsndfile=sf.__libsndfile_version__,
             torch=str(torch.__version__),levels=LEVEL)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    t=time.monotonic()
    with (OUT/'predictions.jsonl').open('w') as f:
        for i,row in enumerate(test):
            torch.manual_seed(seed+i)
            m=message(1,'cpu').cuda()
            x=track(row)
            assert x.size(-1)>=2*N
            intro=track(val[i])[...,3*RATE:4*RATE].clamp(-1,1)
            assert intro.norm()>0
            rec=dict(track=row['track'],intro=val[i]['track'],msg=bitstring(m),cases={})
            assert prior[i]['track']==row['track'] and prior[i]['msg']==rec['msg']
            for method in ('base','sync'):
                fn=net.embed if method=='base' else lambda a,b:sync.embed(net,a,b)
                y=torch.cat([fn(x[...,j:j+N],m) for j in (0,N)],-1).clamp(-1,1)
                for name,z,k in variants(y,intro):
                    case=rec['cases'].setdefault(name,dict(truth=k))
                    if method=='base':
                        case['base']=bitstring(net.extract(z))
                        continue
                    pred,lag,profile=fade.extract(net,z)
                    center=z[...,sync.GUARD+lag:N-sync.GUARD+lag]
                    case.update(lag=lag,profile=profile,sync=bitstring(net.extract(center)),combined=bitstring(pred))
                    if 'mp3' in name:
                        # Separate diagnostic only. Never used in the blind metrics.
                        case['known_lag']=bitstring(net.extract(z[...,sync.GUARD+k:N-sync.GUARD+k]))
            for method in ('base','sync','combined'):
                assert rec['cases']['clean'][method]==prior[i][method]['clean']
            print(json.dumps(rec),file=f,flush=True)
            if (i+1)%10==0: print(i+1,round(time.monotonic()-t,2),flush=True)


if __name__=='__main__':run()
