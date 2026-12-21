import torch as t
import numpy as np
from speech import ROOT,load,save
from functools import lru_cache
t.set_num_threads(2)
@lru_cache(None)
def network():
    model=t.nn.Module()
    model.lstm=t.nn.LSTM(40,256,3,batch_first=True)
    model.linear=t.nn.Linear(256,256)
    model.load_state_dict({k:v for k,v in t.load(ROOT/'pretrained.pt',map_location='cpu',weights_only=True)['model_state'].items() if not k.startswith('similarity_')})
    model.requires_grad_(False)
    # Backpropagation through CPU LSTM, no recurrent dropout.
    return model
def melbank():
    logstep=np.log(6.4)/27
    m=np.linspace(0,15+np.log(8)/logstep,42)
    f=np.where(m<=15,m*200/3,1000*np.exp((m-15)*logstep))
    a,b,c=f[:-2,None],f[1:-1,None],f[2:,None]
    u=np.arange(201)*40
    return t.tensor(np.maximum(0,np.minimum((u-a)/(b-a),(c-u)/(c-b)))*2/(c-a),dtype=t.float32)
bank=melbank()
def emb(x):
    m=network()
    x=x/(x.square().mean().sqrt()+1e-8)*0.032
    p=t.stft(x,400,160,window=t.hann_window(400),return_complex=True,pad_mode='constant').abs().square()
    features=(bank@p).T
    if len(features)<160:features=t.nn.functional.pad(features,(0,0,0,160-len(features)))
    starts=sorted(set(list(range(0,len(features)-159,80))+[len(features)-160]))
    _,(h,_)=m.lstm(t.stack([features[k:k+160] for k in starts]))
    z=t.nn.functional.normalize(t.relu(m.linear(h[-1])),dim=1)
    return t.nn.functional.normalize(z.mean(0),dim=0)
def vec(x):return emb(t.as_tensor(x,dtype=t.float32))
def defend(x):
    x=t.tensor(x,dtype=t.float32)
    orig=emb(x)
    candidates=[vec(load(ROOT/'samples'/f'{n}_source.wav')) for n in ('human_1','libri_2')]
    target=min(candidates,key=lambda v:float(v@orig))
    bound=0.12*x.square().mean().sqrt()
    y=x.clone()
    best=0.; result=x
    for step in range(12):
        y=y.detach().requires_grad_(True)
        v=emb(y)
        loss=v@orig-v@target
        g=t.autograd.grad(loss,y)[0]
        y=(x+(y.detach()-x-bound/4*g.sign()).clamp(-bound,bound)).clamp(-1,1)
        score=float(1-emb(y)@orig)
        if score>best:best,result=score,y
    return result.numpy()
