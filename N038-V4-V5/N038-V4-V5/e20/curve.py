"""Experimental graph of Eq.24 and Eq.25-27/38. No security claim.
The paper supplies no group law. Our reversible coordinate convention labels
sampled graph points cyclically in increasing ordinate order, breaking ties by x.
Never use this research-only convention to protect data. It admits trivial key recovery.
"""
import numpy as np
from functools import lru_cache

N=65521
BASE=293

@lru_cache(maxsize=6)
def graph(terms=16):
    x=np.arange(N,dtype=float)/N
    # g=0..15. Eq.24 in the PDF does not state a truncation index.
    y=sum(np.sin(np.pi*2**g*x)/2**g for g in range(terms))
    rank_to_x=np.argsort(np.round(y,10),kind='stable')
    x_to_rank=np.argsort(rank_to_x)
    return rank_to_x,x_to_rank

def scale(k,a,terms=16):
    back,rank=graph(terms)
    return back[(np.asarray(k,dtype='i8')*rank[a])%N]

def add(a,b,terms=16):
    back,rank=graph(terms)
    return back[(rank[a]+rank[b])%N]

def encode(image,private,rng,*,terms=16):
    if image.shape!=(16,16) or not np.isin(image,(0,1)).all():raise ValueError('Expected binary 16x16 logo')
    if not 0<private<N:raise ValueError('Bad scalar')
    m=np.packbits(image.ravel()).astype('i8')
    q=rng.integers(1,N,len(m),dtype='i8')
    pk=scale(private,BASE,terms)
    c1=scale(q,BASE,terms)
    c2=add(m,scale(q,pk,terms),terms)
    vals=np.stack([c1,c2],axis=1).astype('>u2')
    return np.unpackbits(np.frombuffer(vals.tobytes(),dtype='u1'))

def decode(bits,private,*,terms=16):
    if bits.shape!=(1024,) or not np.isin(bits,(0,1)).all():raise ValueError('Ciphertext length')
    codes=np.frombuffer(np.packbits(bits).tobytes(),dtype='>u2').astype('i8').reshape(-1,2)
    if np.any(codes>=N):raise ValueError('Invalid ciphertext point')
    z=add(codes[:,1],scale(-private,codes[:,0],terms),terms)
    if np.any(z>255):raise ValueError('Damaged message point')
    return np.unpackbits(z.astype('u1')).reshape(16,16)

def logo():
    # Fixed, non-secret, binary research mark.
    a=np.zeros((16,16),dtype='u1')
    a[[0,-1],:]=1
    a[:,[0,-1]]=1
    for y in range(3,13):
        a[y,[3,4,11,12]]=1
        col=3+round((y-3)*8/9)
        a[y,col:col+2]=1
    return a
