"""Small SE-ResNet + GRU + global style token reference adapter."""
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio

class SEBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.SiLU(),
                                nn.Conv1d(c,c,3,padding=1),nn.GroupNorm(8,c))
        self.gate=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(c,c//4,1),nn.SiLU(),
                                nn.Conv1d(c//4,c,1),nn.Sigmoid())
    def forward(self,x):
        h=self.body(x)
        return F.silu(x+h*self.gate(h))

class Style(nn.Module):
    def __init__(self,spk_dim,skip=False):
        super().__init__()
        self.se=nn.Sequential(nn.Conv1d(80,96,5,stride=2,padding=2),
                              *[nn.Sequential(SEBlock(96),nn.AvgPool1d(2)) for _ in range(3)],
                              SEBlock(96),SEBlock(96))
        self.gru=nn.GRU(96,128,batch_first=True,bidirectional=True)
        self.tokens=nn.Parameter(torch.randn(10,256)*.35)
        self.attn=nn.MultiheadAttention(256,8,batch_first=True)
        self.norm=nn.LayerNorm(256)
        self.stats=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,256)) if skip else None
        self.project=nn.Linear(256,spk_dim)
        nn.init.normal_(self.project.weight,std=.002)
        nn.init.zeros_(self.project.bias)
    def forward(self,mel):
        seq=self.se(mel).transpose(1,2)
        h,_=self.gru(seq)
        q=F.layer_norm(h.mean(1),(256,)).unsqueeze(1)
        tokens=self.tokens.tanh().unsqueeze(0).expand(q.size(0),-1,-1)
        z,_=self.attn(q,tokens,tokens,need_weights=False)
        style=z[:,0]
        if self.stats is not None:
            # Direct time-pooled acoustic path to reduce style-token collapse.
            a=mel.mean(-1)
            b=mel.std(-1)
            stats=torch.cat([a-a.mean(-1,keepdim=True),b-b.mean(-1,keepdim=True)],1)
            style=style+self.stats(stats)*.15+q[:,0]*.08
        return self.norm(style)
    def cond(self,z):
        return self.project(z)

def logmel_module():
    return torchaudio.transforms.MelSpectrogram(sample_rate=16000,n_fft=1024,win_length=800,
        hop_length=160,f_min=40,f_max=7800,n_mels=80,power=1.)

def logmel(mel,x):
    return mel(x).clamp_min(1e-5).log()

def relative_f0(x,frames):
    # Lightweight fallback for builds whose YAAPT op cannot run on Windows.
    seg=F.pad(x,(320,320)).unfold(-1,640,160)
    seg=seg-seg.mean(-1,keepdim=True)
    corr=torch.fft.irfft(torch.fft.rfft(seg,n=2048).abs().square())
    val,lag=corr[...,35:230].max(-1)
    voiced=(val>.35*corr[...,0]) & (corr[...,0]>corr[...,0].amax(-1,keepdim=True)*.0006)
    pitch=16000/(lag.float()+35)
    count=voiced.sum(-1,keepdim=True).clamp_min(1)
    mean=(pitch*voiced).sum(-1,keepdim=True)/count
    pitch=(pitch-mean)*voiced
    sd=((pitch.square().sum(-1,keepdim=True)/count).clamp_min(1)).sqrt()
    return F.interpolate((pitch/sd).unsqueeze(1),size=frames,mode='nearest')

def assemble(bn,f0,spk):
    return torch.cat([bn,f0,spk.unsqueeze(-1).expand(-1,-1,bn.shape[-1])],dim=1)
