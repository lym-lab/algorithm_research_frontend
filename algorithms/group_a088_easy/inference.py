"""Inference for FACodec residual-through and Two, without historical workspace imports."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'third_party'))
from ns3_codec import FACodecEncoder,FACodecDecoder
from model_parts import Gate,contour,Predict,indices,peak

class Engine:
    def __init__(self,assets,device='cpu'):
        self.assets=Path(assets).resolve();self.device=device;self.current=None
        torch.set_num_threads(max(1,int(os.environ.get('EASY_CPU_THREADS','4'))))
        manifest=json.loads((HERE/'weights-manifest.json').read_text())
        self.manifest=manifest
        self.e=FACodecEncoder(ngf=32,up_ratios=[2,4,5,5],out_channels=256)
        self.d=FACodecDecoder(in_channels=256,upsample_initial_channel=1024,ngf=32,up_ratios=[5,5,4,2],vq_num_q_c=2,vq_num_q_p=1,vq_num_q_r=3,vq_dim=256,codebook_dim=8,codebook_size_prosody=10,codebook_size_content=10,codebook_size_residual=10,use_gr_x_timbre=True,use_gr_residual_f0=True,use_gr_residual_phone=True)
        self.e.load_state_dict(self.load('encoder.bin'));self.d.load_state_dict(self.load('decoder.bin'))
        for m in [self.e,self.d]:m.eval().requires_grad_(False).to(device)
        self.bank=self.load('pool.pt').to(device);self.mu=self.bank.mean(0)
        self.radius=(self.bank-self.mu).norm(dim=-1).square().mean().sqrt()
        self.base=self.load('D2000.pt');assert self.base['arm']=='D'
        self.gate=Gate().to(device);self.gate.load_state_dict(self.base['gate']);self.gate.eval()
        self.predictor=None;self.emotion=None
    def load(self,name):
        p=self.assets/name
        if not p.is_file():raise RuntimeError('Required model asset is missing: '+name)
        if hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=self.manifest[name]['sha256']:raise RuntimeError('Asset checksum mismatch: '+name)
        return torch.load(p,map_location='cpu',weights_only=True)
    def select(self,mode):
        if mode==self.current:return
        state=self.base
        if mode=='two':
            state=self.load('A20000.pt')
            if self.predictor is None:
                self.predictor=Predict(self,{k:state['R'][k] for k in ('hm','hs','sm','ss')}).to(self.device)
                self.predictor.load_state_dict(state['R']);self.predictor.eval().requires_grad_(False)
                from emotion6.model import Emotion2vec
                cfgpath=self.assets/'emotion-config.yaml'
                if hashlib.file_digest(cfgpath.open('rb'),'sha256').hexdigest()!=self.manifest['emotion-config.yaml']['sha256']:raise RuntimeError('Emotion config checksum mismatch')
                self.emotion=Emotion2vec(**yaml.safe_load(cfgpath.read_text().replace('norm_eps: 1e-05','norm_eps: 0.00001')))
                st=self.load('emotion2vec_base.pt')['model'];self.emotion.load_state_dict({k:st[k] for k in self.emotion.state_dict()});self.emotion.to(self.device).eval().requires_grad_(False)
        nn.ModuleList([self.d.model[i] for i in (3,4,6)]).load_state_dict(state.get('decoder',self.base['decoder']))
        self.current=mode
    @torch.inference_mode()
    def run(self,audio,mode='d2000',seed=2025,key=None):
        if mode not in ('d2000','two'):raise ValueError('Unsupported method')
        self.select(mode)
        w=np.asarray(audio,dtype=np.float32);key=key or hashlib.sha256(w.tobytes()).hexdigest()
        x=torch.from_numpy(w.copy()).to(self.device)[None];n=len(w);u=F.pad(x,(0,(-n)%200))
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}/{key}'.encode()).digest()[:8],'little'))
        ix=rng.choice(len(self.bank),5,replace=False)
        if mode=='d2000':
            s=self.mu+F.normalize(self.bank[ix].mean(0,keepdim=True)-self.mu,dim=1)*self.radius
            _,_,_,q,_=self.d(self.e(u[:,None]),eval_vq=False,vq=True)
            z,_=self.gate(q,contour(u))
        else:
            a=self.bank[ix[:2]].mean(0,keepdim=True)-self.mu
            b=torch.from_numpy(rng.standard_normal(256)).float().to(self.device)[None]*self.bank.std(0,unbiased=False)
            s=self.mu+F.normalize(.75*F.normalize(a)+.25*F.normalize(b))*self.radius
            ids=indices(self,u);h=self.emotion.extract_features(F.layer_norm(x,(n,)),padding_mask=None)['x'].float().mean(1)
            z=self.predictor.regenerate(ids,s,h)[0]
        y=peak(self.d.inference(z.contiguous(),s)[:,0,:n])[0].cpu().numpy()
        if y.shape!=w.shape or not np.isfinite(y).all():raise RuntimeError('Invalid inference output')
        return y,key
