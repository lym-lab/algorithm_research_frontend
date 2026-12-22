"""Experiment A1: no ESD, no test. Run from the A085 root with -B.
Limit by total step, wall time and STOP file. Same fixed dev reconstruction check after reload.
"""
import argparse,os,time,sys,math,shutil
from datetime import datetime
from collections import Counter
from pathlib import Path
import json,torch
from torch.nn import functional as F
from a_model import Synth,Mel,discriminators,config,step
from a_data import Pool,SEED,RUN,sha,assemble,dev

def now():return datetime.now().astimezone().isoformat(timespec="seconds")
def put(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    if p.suffix=='.pt':
        torch.save(obj,tmp)
    else:tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

@torch.no_grad()
def probe(g,mel,batch):
    g.eval()
    x,b,p,l=batch
    m=mel(p,True)
    emb=g.style(m,l)
    y=g(b,m,l)
    per=(mel(y)-mel(x)).abs().mean((1,2))
    rec=dict(center_mel_l1=per.mean().item(),per_item=per.tolist(),
        style_mean_sd=emb.std(0).mean().item(),pred_rms=y.square().mean().sqrt().item())
    assert all(math.isfinite(v) for v in rec['per_item'])
    g.train()
    return rec

@torch.no_grad()
def lengths_test(g,mel,pool):
    import numpy as np
    rows=[]
    for i in (0,1):
        with np.load(pool.items[i][2]) as z:rows.append((z['x'],z['bn']))
    from paper_reuse import inventory
    allrows,_=inventory()
    ix=sorted(range(len(allrows)),key=lambda j:int(allrows[j]["frames_24k"]))
    for j in (ix[0],ix[-1]):
        with np.load(pool.items[j][2]) as z:rows.append((z['x'],z['bn']))
    g.eval()
    real,b,p,l=assemble(rows)
    s=g.style(mel(p,True),l)
    diffs=[]
    for i,pair in enumerate(rows):
        _,_,q,n=assemble([pair])
        single=g.style(mel(q,True),n)
        diffs.append((single[0]-s[i]).abs().max().item())
    assert max(diffs)<1e-4,diffs
    assert g(b,mel(p,True),l).shape==real.shape
    g.train()
    return dict(lengths=l.tolist(),absolute_difference=diffs,shortest_batch_samples=real.shape[-1])

def main(target,minutes,resume):
    cap=360 if resume and target==20000 else 120
    if not __debug__ or not 0<target<=239700 or not 0<minutes<=cap:raise ValueError('bounds')
    started=time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    assert torch.cuda.mem_get_info()[0]>6*2**30
    assert shutil.disk_usage('.').free>24*2**30
    RUN.mkdir(exist_ok=True)
    ckpt=RUN/'latest.pt'
    if ckpt.exists()!=resume:raise RuntimeError('Use --resume only with an existing checkpoint')
    if (RUN/'STOP').exists():raise RuntimeError('STOP requested')
    t=config['train']
    assert (t['batch'],t['optimizer'],t['initial_lr'],t['epoch_decay'])==(16,'Adam',.001,.998)
    assert t['auxiliary_losses']==[] and t['content_frozen'] and not t['use_external_pitch']
    pool=Pool()
    g=Synth().cuda()
    d=discriminators().cuda()
    mel=Mel().cuda()
    def optim(net):
        return torch.optim.Adam(net.parameters(),lr=.001,betas=(.8,.99),foreach=False)
    og,od=optim(g),optim(d)
    ids,pairs=dev()
    validation=assemble(pairs)
    sig=dict(pool=pool.signature,seed=SEED,hifi=config['hifi_revision'],dev=ids,
             modules={f:sha(Path(__file__).with_name(f)) for f in ['a_model.py','a_data.py','paper_protocol.json','paper_gan_probe.py']})
    log=RUN/'events.jsonl'
    def record(event,**more):
        row=dict(at=now(),event=event,**more)
        with log.open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(event,more.get('step'),more.get('mean_loss'),more.get('reason'),flush=True)
    i=0; counts=Counter(); initial=None
    if resume:
        snap=torch.load(ckpt,map_location='cpu',weights_only=True,mmap=True)
        assert snap['signature']==sig
        i=snap['step']
        for key,net in [('g',g),('d',d),('og',og),('od',od)]:net.load_state_dict(snap[key])
        assert len(og.state)==len(list(g.parameters())) and len(od.state)==len(list(d.parameters()))
        assert all(int(st['step'])==i for opt in [og,od] for st in opt.state.values())
        assert snap['next']==pool.ids(i)
        initial=snap['initial']
        counts.update(snap['counts'])
        measured=probe(g,mel,validation)
        diff=max(abs(a-b) for a,b in zip(measured['per_item'],snap['validation']['per_item']))
        assert diff<1e-4,diff
        torch.set_rng_state(snap['cpu_rng'])
        torch.cuda.set_rng_state(snap['gpu_rng'])
        del snap
        record('resumed',step=i,dev_max_abs_delta=diff,optimizer_steps_verified=True,next_batch_verified=True)
    else:
        assert not log.exists()
        test=lengths_test(g,mel,pool)
        initial=probe(g,mel,validation)
        put(RUN/'config.json',dict(signature=sig,initial=initial,length_check=test,
            hardware=torch.cuda.get_device_name(),torch=torch.__version__,scope='A1 alternate train corpora only',
            architecture='5x two Conv1d SE blocks with framewise LayerNorm, GRU, 10 GST, 8 heads, 256-d, V1 adapted 320',
            sampling='uniform shuffled utterances, full-length style, random aligned segments <=26 frames, batch 16',
            data='33236 LibriTTS + 335 RAVDESS + 3522 CREMA-D, no ESD; no IEMOCAP',
            source=sha(__file__),generator_params=sum(p.numel() for p in g.parameters()),
            discriminator_params=sum(p.numel() for p in d.parameters())))
        record('initial',step=0,validation=initial)
    if target<=i:raise ValueError('target must exceed current step')
    begin=i; tick=time.monotonic(); bucket=[]; saved_at=i
    record('start',step=i,target=target,minutes=minutes)
    def save_latest():
        val=probe(g,mel,validation)
        if shutil.disk_usage(RUN).free<22*2**30:raise RuntimeError('space below reserve')
        put(ckpt,dict(signature=sig,step=i,g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),
            counts=dict(counts),validation=val,initial=initial,next=pool.ids(i),
            cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()))
        record('saved',step=i,validation=val)
        if target==20000 and i in (10000,15000,20000):
            put(RUN/f'g_{i}.pt',dict(signature=sig,step=i,g=g.state_dict(),counts=dict(counts)))
    reason='target'
    while i<target:
        if (RUN/'STOP').exists() or time.monotonic()-started>60*minutes:
            reason='stop_file' if (RUN/'STOP').exists() else 'time_limit'
            break
        batch,idx=pool.batch(i)
        epoch=i*16//pool.n
        lr=t['initial_lr']*t['epoch_decay']**epoch
        for opt in [og,od]:opt.param_groups[0]['lr']=lr
        losses=step(g,d,og,od,mel,batch)
        i+=1
        counts.update(pool.items[j][0] for j in idx)
        bucket.append(losses)
        if i%25==0 or i==target or i==begin+1:
            mean=[sum(a)/len(bucket) for a in zip(*bucket)]
            rec=dict(step=i,epoch=epoch,lr=lr,mean_loss=mean,counts=dict(counts),
                seconds_per_step=(time.monotonic()-tick)/(i-begin),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            record('train',**rec)
            put(RUN/'progress.json',dict(**rec,at=now(),target=target))
            bucket=[]
        if i%250==0 or i==target or (RUN/'STOP').exists() or time.monotonic()-started>60*minutes:
            save_latest()
            saved_at=i
    if i!=saved_at:save_latest()
    record('end',step=i,reason=reason)
    put(RUN/'last_exit.json',dict(at=now(),step=i,reason=reason,requested=target))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--to',required=True,type=int)
    ap.add_argument('--minutes',type=float,default=30)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    main(a.to,a.minutes,a.resume)
