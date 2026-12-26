"""Portable inference definitions extracted from the group's trained models."""
import torch as t
from torch import nn
from torch.nn import functional as F


def contour(x):
    # 40 ms normalized autocorrelation, 12.5 ms hop. Soft distribution over lags.
    a=F.pad(x.float(),(320,320)).unfold(1,640,200)[:,:x.size(1)//200]
    e=a.square().mean(-1).clamp_min(1e-8).log()*.5
    a=a-a.mean(-1,keepdim=True)
    ac=t.fft.irfft(t.fft.rfft(a,n=1024).abs().square(),n=1024)
    ac=ac[...,40:268]/ac[...,:1].clamp_min(.0001)
    weight=F.softmax(ac*32.,-1)
    tone=(weight*(16000./t.arange(40,268,device=x.device)).log()).sum(-1)
    voicing=t.sigmoid(16*((weight*ac).sum(-1)-.4))*t.sigmoid(4*(e+6.5))
    def norm(v,mask):
        m=mask.sum(1,keepdim=True).clamp_min(1)
        diff=v-(v*mask).sum(1,keepdim=True)/m
        return (diff/((diff.square()*mask).sum(1,keepdim=True)/m+.01).sqrt()).clamp(-4,4)
    return t.stack([norm(tone,voicing)*voicing,norm(e,t.ones_like(e)),voicing],1)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(771,128,5,padding=2),nn.GELU(),
            nn.Conv1d(128,128,5,padding=6,dilation=3),nn.GELU(),nn.Conv1d(128,512,1))
        nn.init.zeros_(self.conv[-1].weight);nn.init.zeros_(self.conv[-1].bias)
    def forward(self,q,curve):
        p,c,r=q
        a,d=self.conv(t.cat([p,c,r-r.mean(-1,keepdim=True),curve],1)).chunk(2,1)
        gate=a.sigmoid()
        change=.1*d.tanh()
        regular=(gate.diff(dim=-1).square().mean()+change.mean(-1).square().mean()+
                 (gate.mean(-1)-.5).square().mean())
        return p+c+gate*r+change,regular

class Reverse(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,a):
        ctx.a=a
        return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):return -ctx.a*grad,None

class Predict(nn.Module):
    def __init__(self,net,stats):
        super().__init__()
        for k,v in stats.items(): self.register_buffer(k,v.float())
        books=[]
        for q in net.d.quantizer:
            for layer in q.layers:
                books.append(layer.out_proj(layer.get_emb()).detach().cpu())
        self.register_buffer('books',t.stack(books))
        self.emo=nn.Sequential(nn.Linear(768,192),nn.GELU(),nn.Linear(192,64),nn.LayerNorm(64))
        self.adv=nn.Sequential(nn.Linear(64,192),nn.GELU(),nn.Dropout(.15),nn.Linear(192,211))
        self.recover=nn.Linear(64,768)
        d=384
        self.input=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,d))
        self.style=nn.Linear(256,d)
        self.feel=nn.Linear(64,d)
        self.local=nn.Conv1d(d,d,9,padding=4,groups=d)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(d,6,1536,.08,'gelu',batch_first=True,norm_first=True) for _ in range(6))
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,3072)
    def pc(self,ids):
        a,b,c=ids.long().unbind(1)
        return self.books[0][a],self.books[1][b]+self.books[2][c]
    def forward(self,ids,sp,h,rev=0.):
        p,c=self.pc(ids)
        em=((h-self.hm)/self.hs).clamp(-6,6)
        e=self.emo(em)
        cond=self.style(((sp-self.sm)/self.ss).clamp(-6,6))+.6*self.feel(e)
        z=self.input(t.cat([p,c],-1))
        z=z+self.local(z.transpose(1,2)).transpose(1,2)+cond[:,None]*.5
        for block in self.blocks:z=block(z)
        logits=self.head(self.norm(z)).reshape(*z.shape[:2],3,1024)
        return logits,self.adv(Reverse.apply(e,rev)),self.recover(e),em
    def regenerate(self,ids,sp,h,rev=0.):
        logits,a,u,em=self(ids,sp,h,rev)
        # Temperature-sharpened expectation in frozen residual codebooks.
        weights=(logits.float()/.70).softmax(-1)
        residual=sum(weights[:,:,i]@self.books[i+3] for i in range(3))
        p,c=self.pc(ids)
        return (p+c+residual).transpose(1,2),a,u,em,logits

def indices(net,x):
    # Do not even compute the source residual during anonymous inference.
    enc=net.e(x[:,None])
    return t.cat([net.d.quantizer[i](enc)[1] for i in (0,1)],0).transpose(0,1).contiguous()

def peak(y):
    assert t.isfinite(y).all() and (y.abs().amax(1)>0).all()
    return y*(.985/y.abs().amax(1,keepdim=True)).clamp_max(1.)