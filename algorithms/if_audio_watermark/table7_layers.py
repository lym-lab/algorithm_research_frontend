"""Engineering control: full PCM parity payload plus a protected 16x16 image layer."""
import hashlib
import sys
import zlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import rfft,irfft
from scipy.io import wavfile
from scipy.signal import butter,sosfreqz
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order

N=882000
FS=44100
COUNT=288
STEPS=1.012**np.arange(0,1160)


def rng(key,label):
    seed=hashlib.sha256((label+"/"+key).encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8],"big"))


def load(wav):
    rate,y=wavfile.read(wav)
    if y.dtype==np.int32 and not np.any(y&65535):
        y=(y>>16).astype(np.int16)
    if rate!=FS or y.shape!=(N,) or y.dtype!=np.int16:
        raise ValueError("Expected 20 s, 44.1 kHz, mono PCM")
    return y.astype(float)


def logo(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert("L"))
    if a.shape!=(128,128) or not np.isin(a,[0,255]).all():
        raise ValueError("Expected binary 128x128")
    return (a>0).astype(np.uint8)


def detail(key):
    gen=rng(key,"detail")
    return gen.choice(N,16416,replace=False),gen.integers(0,2,16416,dtype=np.uint8)


def crc(bits):
    return np.unpackbits(np.frombuffer(zlib.crc32(np.packbits(bits).tobytes()).to_bytes(4,"big"),np.uint8))


def channel(key,band):
    gen=rng(key,band)
    lo,hi=(1520,2310) if band=="low" else (11400,19000)
    size=48 if band=="low" else 144
    bins=gen.choice(np.arange(20*lo,20*hi),COUNT*size,replace=False).reshape(COUNT,size)
    v=np.exp(2j*np.pi*gen.random(bins.shape))/np.sqrt(2*size)
    return bins,v,gen.random(COUNT)*2-1


def project(spectrum,bins,v):
    return 2*np.real((spectrum[bins]*v.conj()).sum(axis=1))


def signs(key):
    gen=rng(key,"coarse-mask")
    return gen.choice([-1.,1.],COUNT)


def carrier_wave(x,coarse,key,budget,protect_edges=False):
    symbol=np.r_[2.*coarse.ravel()-1,np.ones(32)]*signs(key)
    spectrum=rfft(x,norm="ortho")
    b,v,d=channel(key,"low")
    c=project(spectrum,b,v)
    step=STEPS[STEPS<=np.sqrt(.10*budget*3/COUNT)][-1]
    parity=(symbol>0).astype(float)
    target=step*(2*np.rint((c/step-d-parity)/2)+d+parity)
    remaining=budget-np.sum((target-c)**2)
    spectrum[b]+=(target-c)[:,None]*v
    b,v,_=channel(key,"high")
    c=project(spectrum,b,v)
    if protect_edges:
        neighbors=np.pad(coarse,1,mode="edge")
        differences=sum((v!=coarse).astype(float) for v in
                        (neighbors[:-2,1:-1],neighbors[2:,1:-1],neighbors[1:-1,:-2],neighbors[1:-1,2:]))
        weights=np.r_[.76+.34*differences.ravel(),np.ones(32)]
        symbol=symbol*weights/np.sqrt(np.mean(weights**2))
    # Solve ||a*s-c||^2 = remaining for the largest nonnegative amplitude.
    avg=np.mean(c*symbol)
    amp=avg+np.sqrt(max(0.,avg**2+(remaining-c@c)/COUNT))
    spectrum[b]+=(amp*symbol-c)[:,None]*v
    return np.clip(np.rint(irfft(spectrum,n=N,norm="ortho")),-32768,32767).astype(np.int16)


def embed(host,reference,key,out):
    x=load(host)
    image=logo(reference)
    coarse=image.reshape(16,8,16,8).mean(axis=(1,3))>=.5
    y=carrier_wave(x,coarse,key,(x@x)*10**(-36.1/10))
    at,mask=detail(key)
    code=np.r_[image.ravel(),crc(image)]^mask
    y[at]=(y[at]&-2)|code.astype(np.int16)
    wavfile.write(out,FS,y)


def responses(bins,band):
    yield "direct",1.
    types=("low",) if band=="low" else ("high",)
    for kind in types:
        for cut in (5000,8000):
            _,h=sosfreqz(butter(6,cut,fs=FS,btype=kind,output="sos"),
                         worN=bins.ravel()/20,fs=FS)
            yield f"{kind}{cut}",1/h.reshape(bins.shape)


def high_read(spectrum,key):
    bins,v,_=channel(key,"high")
    mask=signs(key)
    candidates=[]
    for name,inv in responses(bins,"high"):
        z=2*np.real((spectrum[bins]*inv*v.conj()).sum(axis=1))*mask
        a=z[-32:].mean()
        var=max(1.,np.mean((z[-32:]-a)**2))
        weight=max(0.,a)/var
        candidates.append((a/np.sqrt(var),name,np.clip(2*weight*z[:256],-32,32)))
    score,name,llr=max(candidates,key=lambda r:r[0])
    return (llr if score>.55 else llr*0),name,score


def low_read(spectrum,key):
    bins,v,d=channel(key,"low")
    mask=signs(key)
    pilots=(mask[-32:]>0).astype(float)
    best=None
    for name,inv in responses(bins,"low"):
        c=2*np.real((spectrum[bins]*inv*v.conj()).sum(axis=1))
        for factor in (1.,.5,2.):
            steps=STEPS*factor
            q=c[None,:]/steps[:,None]-d
            ep=q[:,-32:]-pilots
            pilot_loss=np.mean((ep-2*np.rint(ep/2))**2,axis=1)
            all_loss=np.mean((q-np.rint(q))**2,axis=1)
            cost=pilot_loss+all_loss
            j=cost.argmin()
            if best is None or cost[j]<best[0]:
                best=(cost[j],name,q[j].copy(),pilot_loss[j])
    _,name,q,noise=best
    raw=q[:256]
    llr=((raw-2*np.rint(raw/2))**2-(raw-1-2*np.rint((raw-1)/2))**2)*mask[:256]/(2*max(noise,.005))
    # A lattice search over many steps can fit random pilots. Require
    # simultaneous concentration on the grid across the independent data bins.
    grid=np.mean((raw-np.rint(raw))**2)
    return (np.clip(llr,-32,32) if noise<.14 and grid<.065 else np.zeros(256)),name,noise


def regularize(llr):
    idx=np.arange(256).reshape(16,16)
    a=np.r_[idx[:-1].ravel(),idx[:,:-1].ravel()]
    b=np.r_[idx[1:].ravel(),idx[:,1:].ravel()]
    source,sink=256,257
    rows=np.r_[np.full(256,source),idx.ravel(),a,b]
    cols=np.r_[idx.ravel(),np.full(256,sink),b,a]
    capacity=np.r_[np.maximum(llr,0),np.maximum(-llr,0),np.full(len(a)*2,1.65)]
    graph=coo_matrix((np.rint(1000*capacity).astype(np.int64),(rows,cols)),shape=(258,258)).tocsr()
    flow=maximum_flow(graph,source,sink)
    residual=graph-flow.flow
    residual.eliminate_zeros()
    reached=breadth_first_order(residual,source,return_predecessors=False)
    return np.isin(idx,reached)


def extract(wav,key,out):
    y=load(wav)
    at,mask=detail(key)
    code=(y[at].astype(np.int16)&1).astype(np.uint8)^mask
    if np.array_equal(crc(code[:16384]),code[16384:]):
        result=code[:16384].reshape(128,128)
        mode="full-crc"
    else:
        spectrum=rfft(y,norm="ortho")
        a,hn,hs=high_read(spectrum,key)
        b,ln,ls=low_read(spectrum,key)
        result=regularize(a+b).repeat(8,0).repeat(8,1)
        mode=f"coarse {hn} {hs:.3f} {ln} {ls:.3f}"
    Image.fromarray((result*255).astype(np.uint8)).convert("1").save(out)
    return mode


if __name__=="__main__":
    print(extract(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])))
