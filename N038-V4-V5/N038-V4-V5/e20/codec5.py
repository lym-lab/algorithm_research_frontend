"""Low-band project extension. 16 kHz mono. Public location bitmap is selected
only on unmarked audio. The receiver has neither reference nor true rate."""
import numpy as np
from scipy.signal.windows import tukey
from scipy.fft import rfft,irfft
from functools import lru_cache
from n038.pc_directional import forward,inverse
from n038.audio import haar_forward,haar_inverse
from n038.paper_frontend import correlation_svd
from network import pack
from frozen_interface import waveform
T=96
BINS=np.arange(12,124,2)
K=1024
M=512
L=K+M
# Interleaved regular repeat-accumulate code with three edges per data bit.
def graph():
    rng=np.random.default_rng(14176)
    cols=[]
    for _ in range(3):
        a=rng.permutation(K).reshape(M,2)
        if cols:
            for i in range(M):
                while np.isin(a[i],np.concatenate([b[i] for b in cols])).any():
                    j=int(rng.integers(M))
                    if np.isin(a[i],np.concatenate([b[j] for b in cols])).any():continue
                    a[[i,j]]=a[[j,i]]
        cols.append(a)
    data=np.column_stack(cols)
    ix=np.column_stack([data,np.arange(K,L),np.r_[L,np.arange(K,L-1)]])
    return data,ix,rng.permutation(L)
DATA,IX,PERM=graph()
def encode_payload(bits):
    b=np.asarray(bits)
    if b.shape!=(1024,) or not np.isin(b,[0,1]).all():raise ValueError('expected 1024 bits')
    b=b.astype('u1')
    p=np.bitwise_xor.accumulate(np.bitwise_xor.reduce(b[DATA],axis=1))
    return np.r_[b,p][PERM]
def decode_payload(llr):
    prior=np.zeros(L+1);prior[PERM]=np.clip(llr,-9,9);prior[-1]=100.
    posterior=prior.copy();msg=np.zeros(IX.shape)
    for step in range(41):
        out=(posterior<0).astype('u1')
        residual=int((out[IX].sum(axis=1)%2).sum())
        if residual==0 or step==40:return out[:K],step,residual
        a=posterior[IX]-msg
        signs=np.where(a<0,-1.,1.)
        val=abs(a);v=np.partition(val,1,axis=1)
        mag=np.where(val==v[:,0:1],v[:,1:2],v[:,0:1])
        msg=.79*np.prod(signs,axis=1,keepdims=True)*signs*mag
        posterior=prior+np.bincount(IX.ravel(),weights=msg.ravel(),minlength=L+1)
        posterior[-1]=100.
@lru_cache(maxsize=32)
def basis(n):
    grid=np.arange(n//2+1)*512/n
    i=np.rint((grid-BINS[0])/2).astype(int)
    mask=(i>=0)&(i<len(BINS))
    car=np.cos(2*np.pi*(np.arange(n)[None,:]*BINS[:,None]/512+np.random.default_rng(553).random((len(BINS),1))))
    return i.clip(0,len(BINS)-1),mask,tukey(n,.25),car
def measure(x):
    n=len(x)//T
    if not 550<=n<=2400:raise ValueError('expected one complete segment of 2.2 to 9.6 s')
    u=x[:n*T].reshape(T,n)
    step=np.rint(np.linspace(.25,.75,5)*(n-512)).astype(int)
    f=rfft(np.lib.stride_tricks.sliding_window_view(u,512,axis=1)[:,step]*np.hanning(512),axis=-1)
    mag=np.sqrt(np.mean(abs(f)**2,axis=1))/128
    return mag
def features(mag,sel):
    # Adjacent local spectral samples on either side of each carrier.
    m=np.stack([np.hypot(mag[:,BINS],mag[:,BINS-1]*.38),np.hypot(mag[:,BINS],mag[:,BINS+1]*.38)],axis=-1)
    m=m.reshape(-1,2,2)[sel].reshape(48,128)
    return correlation_svd(np.stack(haar_forward(forward(m)),axis=1)).matrix()
def locate(x):
    mag=measure(x)
    e=np.hypot(mag[:,BINS],.55*np.hypot(mag[:,BINS-1],mag[:,BINS+1]))
    cost=np.linalg.norm(e.reshape(-1,2),axis=1)
    sel=np.zeros(cost.shape,dtype=bool)
    sel[np.argsort(cost,kind='stable')[:L]]=True
    return mag,sel
def embed(samples,bits,strength=.95,floor=.00024):
    x=waveform(samples)
    mag,sel=locate(x)
    labels=encode_payload(bits)
    n=len(x)//T;u=x[:n*T].reshape(T,n)
    ix,mask,tap,car=basis(n)
    win=np.stack([labels,1-labels],axis=1).astype(bool)
    c=features(mag,sel)
    e=c[:,0].reshape(-1,2)
    p=(e*win).sum(axis=1);q=(e*~win).sum(axis=1)
    scale=np.clip(3.0-p/np.maximum(q,1e-9),0,1)
    target=np.hypot(p,(strength*np.hypot(p,q)*scale).clip(floor))
    goal=np.where(win,target[:,None],(q*(1-.9*scale))[:,None]).reshape(48,64)
    new=c.copy();new[:,1]*=goal/np.where(c[:,0]>1e-12,c[:,0],1.);new[:,0]=goal
    def norm(C):
        v=inverse(haar_inverse(C[:,0],C[:,1]))
        return np.linalg.norm(v.reshape(-1,2,2),axis=-1)
    before=norm(c);after=norm(correlation_svd(new).matrix())
    gains=np.zeros((len(sel),2));cut=np.zeros_like(gains)
    gains[sel]=np.sqrt(np.maximum(0,after**2-before**2))/np.sqrt(2.)
    cut[sel]=np.clip(1-after/np.maximum(before,1.e-12),0,1.)
    delta=gains.reshape(T,-1)@car-irfft(rfft(u*tap)*mask[None,:]*cut.reshape(T,-1)[:,ix],n=n)
    z=x.copy();z[:n*T]+=(tap*delta).ravel()
    return np.clip(np.rint(z*32768),-32768,32767).astype('<i2'),np.packbits(sel).tobytes()
def extract(samples,public,network_fn=None,padded=True):
    raw=np.asarray(samples)
    y=raw.astype(float) if raw.dtype.kind=='f' else waveform(raw)
    if y.ndim!=1 or not np.all(np.isfinite(y)):raise ValueError('invalid audio')
    if padded:
        nz=np.flatnonzero(y)
        if nz.size and nz[-1]+1>=35200:y=y[:nz[-1]+1]
    sel=np.unpackbits(np.frombuffer(public,'u1')).astype(bool)
    if len(sel)!=T*len(BINS)//2 or sel.sum()!=L:raise ValueError('bad location map')
    c=features(measure(y),sel);p,q=c[:,0,::2].ravel(),c[:,0,1::2].ravel()
    rel=abs(np.log((q+2.e-6)/(p+2.e-6)))
    if network_fn is not None:
        blocks=pack(c,np.arange(48),np.tile(np.arange(32)*2,(48,1)))
        scores=network_fn(blocks).ravel()
        if scores.size!=L or not np.isfinite(scores).all():raise ValueError('invalid network output')
        d=scores>=.5
    else:d=p>=q
    llr=np.where(d,-1.,1.)*np.minimum(rel*5,8.)
    out,steps,residual=decode_payload(llr)
    before=d[np.argsort(PERM)[:K]].astype('u1')
    return out,before,steps,residual
