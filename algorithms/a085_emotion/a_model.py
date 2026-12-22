"""Experiment A: explicit reconstruction of unpublished details, not author code.
10 temporal convolutions = 5 two-layer SE residual blocks. Length masks isolate
real frames. One unidirectional GRU state per utterance. No emotion supervision.
"""
from types import SimpleNamespace
import json,torch,torchaudio
import torch.nn as nn
import torch.nn.functional as F
from paper_gan_probe import V,hifi,config

class SE(nn.Module):
    def __init__(self,stride):
        super().__init__()
        self.stride=stride
        self.c1=nn.Conv1d(80,80,3,stride,1,bias=False)
        self.c2=nn.Conv1d(80,80,3,1,1,bias=False)
        self.n1=nn.LayerNorm(80)
        self.n2=nn.LayerNorm(80)
        self.gate=nn.Sequential(nn.Linear(80,10),nn.ReLU(),nn.Linear(10,80),nn.Sigmoid())
    def forward(self,x,l):
        skip=x[:,:,::self.stride]
        l=(l+self.stride-1)//self.stride
        mask=(torch.arange(skip.size(-1),device=x.device)[None,:]<l[:,None])[:,None,:]
        h=F.relu(self.n1(self.c1(x).transpose(1,2))).transpose(1,2)*mask
        h=self.n2(self.c2(h).transpose(1,2)).transpose(1,2)*mask
        scale=self.gate(h.sum(-1)/l[:,None])
        return F.relu(skip+h*scale.unsqueeze(-1))*mask,l

class StyleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([SE(s) for s in (2,2,2,1,1)])
        self.gru=nn.GRU(80,256,batch_first=True)
        self.tokens=nn.Parameter(.35*torch.randn(10,256))
        self.attn=nn.MultiheadAttention(256,8,batch_first=True)
    def forward(self,m,l):
        mask=torch.arange(m.shape[-1],device=m.device)[None,:]<l[:,None]
        x=m*mask[:,None,:]
        for block in self.blocks:
            x,l=block(x,l)
        seq,_=self.gru(x.transpose(1,2).contiguous())
        query=seq[torch.arange(m.shape[0],device=m.device),l-1].unsqueeze(1)
        bank=self.tokens.tanh().unsqueeze(0).expand(m.shape[0],-1,-1)
        return self.attn(query,bank,bank,need_weights=False)[0][:,0]

class Mel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('fb',torchaudio.functional.melscale_fbanks(
            513,0,8000,80,16000,norm='slaney',mel_scale='slaney').T.contiguous())
        self.register_buffer('window',torch.hann_window(1024))
    def forward(self,x,already_padded=False):
        if not already_padded:x=F.pad(x,(352,352),mode='reflect')
        z=torch.stft(x.squeeze(1),1024,320,1024,self.window,center=False,return_complex=True)
        return (self.fb@(z.abs().square()+1e-9).sqrt()).clamp_min(1e-5).log()

class Synth(nn.Module):
    def __init__(self):
        super().__init__()
        h=SimpleNamespace(**json.loads((V/'config_v1.json').read_bytes()))
        h.upsample_rates=[10,8,2,2]
        h.upsample_kernel_sizes=[20,16,4,4]
        self.style=StyleEncoder()
        self.voc=hifi.Generator(h)
        self.voc.conv_pre=nn.utils.weight_norm(nn.Conv1d(512,512,7,padding=3))
    def forward(self,bn,whole,lens):
        style=self.style(whole,lens)
        cond=torch.cat([bn,style.unsqueeze(-1).expand(-1,-1,bn.size(-1))],1)
        y=self.voc(cond)
        assert y.shape==(len(bn),1,320*bn.size(-1))
        return y

def discriminators():
    return nn.ModuleList([hifi.MultiPeriodDiscriminator(),hifi.MultiScaleDiscriminator()])

def step(g,d,og,od,mel,batch):
    real,bn,padded,lens=batch
    assert not bn.requires_grad and len(bn)==16
    og.zero_grad(set_to_none=True)
    od.zero_grad(set_to_none=True)
    d.requires_grad_(True)
    fake=g(bn,mel(padded,True),lens)
    assert fake.shape==real.shape
    def ld(branch):
        r,f,_,_=branch(real,fake.detach())
        return hifi.discriminator_loss(r,f)[0]
    dl=sum(ld(branch) for branch in d)
    if not torch.isfinite(dl):raise FloatingPointError("nonfinite D")
    dl.backward()
    od.step()
    od.zero_grad(set_to_none=True)
    d.requires_grad_(False)
    def lg(branch):
        _,f,rs,fs=branch(real,fake)
        return hifi.generator_loss(f)[0]+hifi.feature_loss(rs,fs)
    ml=F.l1_loss(mel(fake),mel(real))
    gl=45*ml+sum(lg(branch) for branch in d)
    if not torch.isfinite(gl):raise FloatingPointError("nonfinite G")
    gl.backward()
    og.step()
    return [dl.item(),gl.item(),ml.item()]
