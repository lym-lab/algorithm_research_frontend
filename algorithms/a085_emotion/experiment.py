"""A085 first reference-adapter run. Run from the local project root (not the Git root)."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from model import Style, assemble, logmel, logmel_module, relative_f0

D=Path('data')
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
SR=16000
SEED=17085

def read(name):
    return json.loads((D/(name+'.json')).read_text(encoding='utf8'))

def wave(uid):
    x,sr=sf.read(D/'audio'/(uid+'.wav'),dtype='float32')
    assert sr==SR
    x=torch.from_numpy(x).to(DEVICE).unsqueeze(0)
    return .85*x/x.abs().amax().clamp_min(1e-5)

def save(path,x):
    x=x.detach().float().cpu().reshape(-1)
    if not torch.isfinite(x).all() or x.abs().max()<1e-5: raise ValueError(f'Broken output {path}')
    sf.write(path,x.numpy(),SR,subtype='PCM_16')

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2),encoding='utf8')

class System:
    def __init__(self,skip=False):
        # This old scripted graph otherwise casts convolution inputs without their biases.
        torch._C._jit_set_autocast_mode(False)
        self.sa=torch.jit.load('models/sa.jit',map_location='cpu').eval()
        for p in self.sa.parameters(): p.requires_grad_(False)
        self.sa=self.sa.to(DEVICE)
        self.vocoder=self.sa.hifigan
        self.ns=self.vocoder.conv_pre.weight.shape[1]-257
        self.skip=skip
        self.adapter=Style(self.ns,skip).to(DEVICE)
        self.mel=logmel_module().to(DEVICE)
        print('device',DEVICE,'slots',self.ns,'upsample',self.vocoder.upsample_rates,flush=True)
        assert self.ns==len(self.sa.spk)
        self.step=math.prod(self.vocoder.upsample_rates)
        assert self.step==320

    @torch.no_grad()
    def encode(self,x):
        bn=self.sa.bn_extractor.extract_bn(x).transpose(1,2).float().contiguous()
        assert bn.ndim==3 and bn.shape[1]==256 and torch.isfinite(bn).all()
        f0=relative_f0(x,bn.size(2))
        return bn,f0

    def generate(self,bn,f0,cond):
        y=self.vocoder(assemble(bn,f0,cond))[0].float().reshape(bn.size(0),-1)
        length=bn.size(-1)*self.step
        # Odd first transposed-convolution stride yields one extra sample in this release.
        assert y.shape[-1] in (length,length+1), (y.shape,length)
        return y[...,:length]

    @torch.no_grad()
    def baseline(self,out):
        uid=read('probe')['source'][0]
        x=wave(uid)
        save(out/'source.wav',x)
        bn,f0=self.encode(x)
        print('BN',list(bn.shape),'F0',list(f0.shape),flush=True)
        z=F.one_hot(torch.tensor([self.sa.spk.index('6081')],device=DEVICE),self.ns).float()
        save(out/'id_control.wav',self.generate(bn,f0,z))
        try:
            # Scripted YAAPT allocates CPU tensors internally.
            self.sa.cpu()
            official=self.sa.convert(x.cpu(),'6081')
            save(out/'toolkit.wav',official)
            status='official convert completed'
        except Exception as e:
            status='official convert failed: '+str(e)[-650:]
        finally:
            self.sa.to(DEVICE)
        write(out/'baseline.json',dict(source=uid,bn=list(bn.shape),slots=self.ns,status=status))
        print(status,flush=True)

    @torch.no_grad()
    def examples(self,ids):
        samples=[]
        for i in ids:
            x=wave(i)
            bn,f0=self.encode(x)
            m=logmel(self.mel,x)
            frames=min(bn.size(-1),x.size(-1)//self.step)
            samples.append((bn,f0,x,m,frames))
        return samples

    def train(self,out,steps,n,accum,resume=False,resume_from=None,*,pool=None):
        net=self.adapter.train()
        opt=torch.optim.AdamW(net.parameters(),lr=2e-4)
        ids=read('train')[:n] if pool is None else pool.ids
        assert 1<=n<=len(ids)
        samples=self.examples(ids) if pool is None else None
        length=min(64,min(s[-1] for s in samples)) if pool is None else 64
        assert length>=32
        def batch():
            bn,f0,x,m,total=random.choice(samples) if pool is None else pool.draw()
            start=random.randint(0,total-length)
            return (bn[:,:,start:start+length],f0[:,:,start:start+length],
                    x[:,start*self.step:(start+length)*self.step],m)
        start_step=0
        ck=out/'adapter.pt'
        if resume or resume_from:
            if resume_from and (ck.exists() or (out/'train.jsonl').exists()):
                raise FileExistsError('Choose a new output directory for a separate resumed run')
            state=torch.load(resume_from or ck,map_location=DEVICE,weights_only=True)
            assert state.get('skip',False)==self.skip
            assert state['ids']==ids and state['accum']==accum
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            random.setstate(state['rng'])
            torch.set_rng_state(state['torch_rng'].cpu())
            if DEVICE=='cuda': torch.cuda.set_rng_state(state['cuda_rng'].cpu())
            start_step=state['step']
        elif ck.exists():
            raise FileExistsError('Use --resume or a new --run to preserve results')
        if steps<=start_step: raise ValueError('Set --steps higher than saved step')
        log=out/'train.jsonl'
        if DEVICE=='cuda': torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for step in range(start_step+1,steps+1):
            opt.zero_grad(set_to_none=True)
            total=0.
            for _ in range(accum):
                bn,f0,target,ref=batch()
                z=net(ref)
                pred=self.generate(bn,f0,net.cond(z))
                assert target.shape==pred.shape
                loss=F.l1_loss(logmel(self.mel,pred),logmel(self.mel,target))
                for size in (512,1024):
                    def spec(a):
                        return torch.stft(a,size,hop_length=size//4,window=torch.hann_window(size,device=DEVICE),
                                          return_complex=True).abs()
                    p,t=spec(pred),spec(target)
                    loss=loss+.15*(p-t).norm()/t.norm().clamp_min(1e-5)
                (loss/accum).backward()
                total+=float(loss.detach())/accum
            grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True))
            refgrad=float(net.se[0].weight.grad.norm())
            if step==1 and refgrad<=0: raise RuntimeError('No gradient to reference input')
            opt.step()
            stat=dict(step=step,loss=total,gradient_norm=grad,reference_gradient=refgrad,
                      elapsed=time.perf_counter()-begin,
                      peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1) if DEVICE=='cuda' else 0)
            with log.open('a',encoding='utf8') as f: print(json.dumps(stat),file=f)
            if step==1 or step%20==0 or step==steps: print(stat,flush=True)
            if step%50==0 or step==steps:
                torch.save(dict(step=step,ids=ids,accum=accum,skip=self.skip,model=net.state_dict(),opt=opt.state_dict(),
                                rng=random.getstate(),torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state() if DEVICE=='cuda' else None),out/'saving.tmp')
                (out/'saving.tmp').replace(ck)

    @torch.no_grad()
    def probe(self,out):
        ck=out/'adapter.pt'
        state=torch.load(ck,map_location=DEVICE,weights_only=True)
        net=Style(self.ns,state.get('skip',False)).to(DEVICE).eval()
        net.load_state_dict(state['model'])
        plan=read('probe')
        def vector(i): return net(logmel(self.mel,wave(i)))
        r1,r2=map(vector,plan['reference'])
        vectors={'R1':r1,'repeat':vector(plan['reference'][0]),'R2':r2,'zero':torch.zeros_like(r1)}
        vectors.update({'angry':vector(plan['affect'][1]),'strong':vector(plan['affect'][2])})
        np.savez(out/'vectors.npz',**{k:v.cpu().numpy() for k,v in vectors.items()})
        records=[]
        for n,uid in enumerate(plan['source']):
            x=wave(uid)
            bn,f0=self.encode(x)
            save(out/f'src{n}.wav',x)
            for label,z in vectors.items():
                y=self.generate(bn,f0,net.cond(z))
                name=f'{n}_{label}.wav'
                save(out/name,y)
                records.append(dict(uid=uid,variant=label,path=name,samples=y.numel(),rms=float(y.square().mean().sqrt())))
        write(out/'probe.json',dict(step=state['step'],samples=records,
             checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
             reference_l2=float((r1-r2).norm()),repeat_l2=float((r1-vectors['repeat']).norm())))
        print('Reloaded step',state['step'],'rendered',len(records),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['baseline','train','probe','all'])
    p.add_argument('--run',default='pilot')
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--n',type=int,default=24)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--resume-from',type=Path,help='Read a checkpoint and continue in a fresh directory')
    p.add_argument('--skip',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark=False
    out=Path('runs')/args.run
    out.mkdir(parents=True,exist_ok=True)
    system=System(args.skip)
    if args.mode in ('baseline','all'): system.baseline(out)
    if args.mode in ('train','all'): system.train(out,args.steps,args.n,args.accum,args.resume,args.resume_from)
    if args.mode in ('probe','all'): system.probe(out)
if __name__=='__main__':
    # Avoid a second-call type assertion in the legacy scripted TDNN graph.
    with torch.jit.optimized_execution(False):
        main()
