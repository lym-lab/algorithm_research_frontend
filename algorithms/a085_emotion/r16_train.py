"""Gu et al. Fig 3 local adaptation. Self-reconstruction only. No development labels or pitch."""
import os, time, random, json, math, sys, hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from model import SEBlock, logmel_module, logmel
from dev_cache import setup
from experiment import read

ROOT = Path("runs/r16_1217")
CACHE = Path("runs/night/features")
TZ = timezone(timedelta(hours=8))
END = datetime(2026,12,17,9,tzinfo=TZ).timestamp()
BATCH, FRAMES, SEED = 16, 40, 161217

def now():
    return datetime.now(TZ).isoformat(timespec="seconds")

def put(p,obj):
    tmp = p.with_suffix('.tmp')
    if p.suffix == '.pt':
        torch.save(obj,tmp)
    else:
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for i in range(10):
        try:
            os.replace(tmp,p)
            return
        except PermissionError:
            if i==9: raise
            time.sleep(.08)

class GST(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[nn.Conv1d(80,96,5,2,2)]
        for n in range(10):
            layers.append(SEBlock(96))
            if n in (1,3,5): layers.append(nn.AvgPool1d(2))
        self.se=nn.Sequential(*layers)
        self.gru=nn.GRU(96,256,batch_first=True)
        self.tokens=nn.Parameter(torch.randn(10,256)*.35)
        self.attn=nn.MultiheadAttention(256,8,batch_first=True)
        self.norm=nn.LayerNorm(256)
    def forward(self,m):
        _,h=self.gru(self.se(m).transpose(1,2).contiguous())
        bank=self.tokens.tanh()[None].expand(m.size(0),-1,-1)
        z=self.attn(h.transpose(0,1),bank,bank,need_weights=False)[0][:,0]
        return self.norm(z)

def models():
    net=GST()
    v=torch.jit.load('runs/lab1215/voc.pt',map_location='cpu')
    w=v.conv_pre.weight.detach()
    assert w.shape==(512,504,7)
    # Drop B5 F0 and all ID channels. Keep only the VQ part, initialize GST input.
    v.conv_pre.weight=nn.Parameter(torch.cat([w[:,:256],torch.randn_like(w[:,:256])*.0008],1))
    for p in v.parameters(): p.requires_grad_(True)
    return net.cuda(),v.cuda(),logmel_module().cuda()

def render(net,v,b,m):
    style=net(m)
    z=torch.cat((b,style.unsqueeze(-1).expand(-1,-1,b.size(-1))),dim=1)
    y=v(z)[0].reshape(b.size(0),-1)
    assert y.size(-1)>=320*b.size(-1)
    return y[:,:320*b.size(-1)].float(),style

class Disc(nn.Module):
    """Compact period and scale discriminators for local VRAM budget."""
    def __init__(self,p=0,scale=1):
        super().__init__()
        self.p,self.scale=p,scale
        if p:
            widths=[1,16,48,96,192,192]
            seq=[nn.Conv2d(a,b,(5,1),stride=(3 if i<4 else 1,1),padding=(2,0))
                 for i,(a,b) in enumerate(zip(widths,widths[1:]))]
            seq.append(nn.Conv2d(widths[-1],1,(3,1),padding=(1,0)))
        else:
            seq=[nn.Conv1d(1,16,15,1,7), nn.Conv1d(16,64,41,4,20,groups=4),
                 nn.Conv1d(64,128,41,4,20,groups=8), nn.Conv1d(128,256,41,4,20,groups=16),
                 nn.Conv1d(256,256,5,1,2),nn.Conv1d(256,1,3,1,1)]
        self.layers=nn.ModuleList(seq)
    def forward(self,x):
        if self.p:
            x=F.pad(x,(0,-x.size(-1)%self.p),mode='reflect').reshape(x.size(0),1,-1,self.p)
        else:
            x=x[:,None]
            if self.scale>1:x=F.avg_pool1d(x,self.scale,self.scale)
        feats=[]
        for i,l in enumerate(self.layers):
            x=l(x)
            if i+1<len(self.layers): x=F.leaky_relu(x,.1)
            feats.append(x)
        return feats

def dataset():
    pool=json.loads(Path('runs/night/pool.json').read_bytes())
    tr=pool['rav']+pool['crema']
    assert len(set(tr))==len(tr)==5695 and set(pool['rav'])==set(read('train'))
    assert all(1001<=int(u.split('_')[0])<=1080 for u in pool['crema'])
    assert not set(tr).intersection(read('dev')+read('reference'))
    assert all((CACHE/(u+'.npz')).is_file() for u in tr)
    return tr

def batch(ids,rng):
    X=[];M=[];B=[]
    for u in ids:
        loc=ROOT/'libri_features' if u.startswith('lt_') else CACHE
        with np.load(loc/(u+'.npz')) as c:
            b,x,m=c['bn'][0],c['x'].reshape(-1),c['mel'][0]
        n=min(b.shape[-1],len(x)//320)
        assert n>=FRAMES and b.shape[0]==256 and m.shape[0]==80
        power=np.mean(x[:n*320].reshape(n,320)**2,axis=1)
        center=rng.choice(np.flatnonzero(power>power.max()*.02))
        j=rng.randint(max(0,int(center)-FRAMES+1),min(n-FRAMES,int(center)))
        # Full utterance as style input, common temporal resolution for batched training.
        M.append(F.interpolate(torch.from_numpy(m)[None],size=256,mode="linear",align_corners=False)[0])
        X.append(x[320*j:320*(j+FRAMES)])
        B.append(b[:,j:j+FRAMES])
    return [torch.from_numpy(np.stack(a)).float().cuda() for a in (X,B,M)]

def train(micro):
    assert micro in (1,2,4,8,16)
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    tr=dataset()
    fingerprint=hashlib.sha256(json.dumps(tr).encode()).hexdigest()
    net,v,mel=models()
    net.train(); v.train()
    d=nn.ModuleList([Disc(p) for p in (2,3,5,7,11)]+[Disc(scale=s) for s in (1,2,4)]).cuda()
    body=[p for p in v.parameters() if p is not v.conv_pre.weight and p is not v.conv_pre.bias]
    assert len(body)==len(list(v.parameters()))-2
    opt=torch.optim.Adam([dict(params=net.parameters(),lr=.001),dict(params=v.conv_pre.parameters(),lr=.0001),
                          dict(params=body,lr=.00002)],betas=(.8,.99))
    dop=torch.optim.Adam(d.parameters(),lr=.0002,betas=(.8,.99))
    for g in opt.param_groups+dop.param_groups:g['base']=g['lr']
    rng=random.Random(SEED)
    step=0; order=[]; seen=set(); joined=None
    last=ROOT/'latest.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        joined=ck.get('joined')
        if joined is not None:
            tr+=json.loads((ROOT/'libri_ready.json').read_bytes())['ids']
            fingerprint=hashlib.sha256(json.dumps(tr).encode()).hexdigest()
        assert ck['pool']==fingerprint
        for k,obj in [('net',net),('v',v),('d',d),('opt',opt),('dop',dop)]:obj.load_state_dict(ck[k])
        step=ck['step']; order=ck['order']; seen=set(ck['seen']);rng.setstate(ck['rng'])
        del ck
        print(now(),'resumed',step,flush=True)
    print(now(),torch.cuda.get_device_name(),len(tr),'training IDs',micro,'microbatch',BATCH,'effective',flush=True)
    initial=step; stamp=time.monotonic(); saved=step; save_t=stamp; window=[]
    put(ROOT/'config.json',dict(batch=BATCH,micro=micro,frames=FRAMES,pool_sha256=fingerprint,
        training_count=len(tr),seed=SEED,init='SA voc.pt VQ only; random GST',style='same utterance',
        period=[2,3,5,7,11],scale=[1,2,4],generator_lr=[g['base'] for g in opt.param_groups],end=datetime.fromtimestamp(END,TZ).isoformat()))
    def checkpoint(snapshot=False):
        nonlocal saved,save_t
        info=dict(step=step,pool=fingerprint,joined=joined,net=net.state_dict(),v=v.state_dict())
        put(last,dict(**info,d=d.state_dict(),opt=opt.state_dict(),dop=dop.state_dict(),order=order,seen=sorted(seen),rng=rng.getstate()))
        if snapshot: put(ROOT/f'step_{step:06}.pt',info)
        saved=step; save_t=time.monotonic()
        print(now(),'saved',step,flush=True)
    def preview():
        try:
            from r16_preview import demo
            demo(ROOT,step,net,v,mel,render)
            print(now(),'preview',step,flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
            net.train();v.train()
    while time.time()<END-55 and not (ROOT/'STOP').exists() and step<239700:
        if joined is None and step>=10000 and step%250==0 and (ROOT/'libri_ready.json').exists():
            ready=json.loads((ROOT/'libri_ready.json').read_bytes())
            extra=ready['ids']
            assert ready['md5']=='4a8c202b78fe1bc0c47916a98f3a2ea8' and ready['actors']==247
            assert len(extra)==len(set(extra))>=28000 and all(u.startswith('lt_') and u.replace('_','').isalnum() for u in extra)
            checkpoint(True)
            joined=step
            tr=tr+extra
            order=[]
            fingerprint=hashlib.sha256(json.dumps(tr).encode()).hexdigest()
            put(ROOT/'transition.json',dict(at=now(),step=step,before=5695,after=len(tr),pool=fingerprint))
            print(now(),'LibriTTS joined at',step,len(tr),flush=True)
        ids=[]
        for _ in range(BATCH):
            if not order: order=tr.copy();rng.shuffle(order)
            ids.append(order.pop())
        seen.update(ids)
        decay=.998**(((joined or 0)*BATCH//5695)+((step-(joined or 0))*BATCH//len(tr)))
        for g in opt.param_groups+dop.param_groups:g['lr']=g['base']*decay
        X,B,M=batch(ids,rng)
        opt.zero_grad(set_to_none=True);dop.zero_grad(set_to_none=True)
        values=[]
        for i in range(0,BATCH,micro):
            x,b,m=[a[i:i+micro] for a in (X,B,M)]
            y,style=render(net,v,b,m)
            rec=F.l1_loss(logmel(mel,y),logmel(mel,x))
            # D and G gradients are accumulated independently at the same weights.
            d.requires_grad_(True)
            dl=0
            for z in d:
                real,fake=z(torch.cat((x,y.detach())))[-1].chunk(2)
                dl=dl+(1-real).square().mean()+fake.square().mean()
            (dl*(micro/BATCH)).backward()
            d.requires_grad_(False)
            adv=fm=0
            for z in d:
                real=z(x); fake=z(y)
                adv=adv+(1-fake[-1]).square().mean()
                fm=fm+sum(F.l1_loss(h,t) for h,t in zip(fake,real))
            total=45*rec+adv+2*fm
            (total*(micro/BATCH)).backward()
            values.append(torch.stack([a.detach() for a in (rec,adv,fm,dl,style.std(0,unbiased=False).mean())]))
        if step==initial:
            probes=[net.tokens,v.conv_pre.weight,v.conv_post.weight]
            before=[p.detach().clone() for p in probes]
        gn=torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(v.parameters()),10,error_if_nonfinite=True)
        dn=torch.nn.utils.clip_grad_norm_(d.parameters(),10,error_if_nonfinite=True)
        opt.step(); dop.step()
        if step==initial:
            delta=[float((p.detach()-q).abs().max()) for p,q in zip(probes,before)]
            print('GST, generator input and output max update',delta,flush=True)
            assert all(math.isfinite(a) and a>0 for a in delta)
        step+=1
        window.append(torch.stack(values).mean(0).tolist())
        if step==initial+1 or step%25==0:
            elapsed=time.monotonic()-stamp
            info=dict(at=now(),pid=os.getpid(),step=step,unique=len(seen),examples=step*BATCH,training_count=len(tr),libri_start=joined,
                      sec_per_step=round(elapsed/(step-initial),4),peak_mib=int(torch.cuda.max_memory_allocated()/2**20),
                      saved=saved,**dict(zip(['mel','adv','features','disc','style_std'],np.mean(window,0).round(5).tolist())))
            window=[]
            put(ROOT/'progress.json',info)
            with (ROOT/'train.jsonl').open('a',encoding='utf8') as f: print(json.dumps(info),file=f)
            print(info,flush=True)
        snapshot=step in (200,500,1000,2000,5000) or step%10000==0
        if step==initial+1 or snapshot or time.monotonic()-save_t>=240:
            checkpoint(snapshot)
        if step==initial+1 or snapshot:preview()
    if step>saved:checkpoint()
    if time.time()<END-30 and not (ROOT/'STOP').exists():preview()
    put(ROOT/'finished.json',dict(step=step,at=now(),unique=len(seen),examples=step*BATCH,training_count=len(tr),libri_start=joined))
    print(now(),'finished',step,flush=True)

if __name__=='__main__':
    import threading
    timer=threading.Timer(max(0,END-time.time()-8),lambda:os._exit(9))
    timer.daemon=True
    timer.start()
    with torch.jit.optimized_execution(False):train(int(sys.argv[1]))
