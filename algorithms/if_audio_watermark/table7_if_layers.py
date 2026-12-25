"""Hybrid control: IF residual detail channel and a keyed two-band thumbnail."""
import sys
from pathlib import Path
from budget_codec import levels
from table7_fixed import analyze,positions,stream
from table7_layers import (N,FS,Image,np,wavfile,load,logo,rng,crc,carrier_wave,
                           high_read,low_read,regularize,rfft)


def checksum_sites(key,at):
    candidates=rng(key,"if-check").choice(N,128,replace=False)
    return candidates[~np.isin(candidates,at)][:64]


def codewords(params):
    low,high=levels(params,32.,1)
    # A PCM tie at the floor would erase the bit. Use adjacent PCM values
    # for just those ties; both sides apply the same public rule.
    ties=low==high
    low[ties]=np.minimum(low[ties],32766)
    high[ties]=low[ties]+1
    return low,high


def embed(host,reference,key,out,target_snr):
    x=load(host)
    image=logo(reference)
    coarse=image.reshape(16,8,16,8).mean(axis=(1,3))>=.5
    _,at=positions(len(x))
    check=checksum_sites(key,at)
    bits=image.ravel()^stream(key)
    budget=(x@x)*10**(-target_snr/10)
    available=budget
    for _ in range(8):
        y=carrier_wave(x,coarse,key,available,protect_edges=True)
        header=np.r_[crc(image),rng(key,"if-header").integers(0,2,32)]
        y[check]=(y[check]&-2)|header.astype(np.int16)
        idx,params=analyze(y.astype(float))
        low,high=codewords(params)
        y[idx]=np.where(bits,high,low)
        spent=np.sum((x-y)**2)
        if spent<=budget:
            wavfile.write(out,FS,y)
            return
        available-=1.06*(spent-budget)
        if available<=0:
            break
    raise ValueError("IF and coarse layers exceed the selected SNR budget")


def straight_edges(llr):
    # Row-coordinate minimization of data cost + edge length + corner count.
    # Works in both orientations; all weights are fixed for every image.
    a=regularize(llr).astype(int)
    field=llr.reshape(16,16)
    states=np.arange(2)
    change=states[:,None]!=states[None,:]
    for _ in range(5):
        old=a.copy()
        for canvas,data in ((a,field),(a.T,field.T)):
            for y in range(16):
                neighbors=canvas[[n for n in (y-1,y+1) if 0<=n<16]]
                unary=-data[y,:,None]*states
                unary+=.95*(neighbors[:,:,None]!=states).sum(axis=0)
                cost=unary[0].copy()
                parent=np.zeros((16,2),int)
                for j in range(1,16):
                    other=neighbors[:,j]!=neighbors[:,j-1]
                    corners=(change[None,:,:]!=other[:,None,None]).sum(axis=0)
                    transitions=cost[:,None]+.95*change+1.3*corners
                    parent[j]=transitions.argmin(axis=0)
                    cost=unary[j]+transitions.min(axis=0)
                state=cost.argmin()
                for j in range(15,-1,-1):
                    canvas[y,j]=state
                    state=parent[j,state]
        if np.array_equal(old,a):
            break
    return a


def extract(wav,key,out):
    y=load(wav)
    _,at=positions(len(y))
    header=y[checksum_sites(key,at)].astype(int)&1
    result=None
    if np.array_equal(header[32:],rng(key,"if-header").integers(0,2,32)):
        idx,params=analyze(y)
        low,high=codewords(params)
        raw=y[idx]==high
        detail=raw^stream(key)
        if np.all(raw|(y[idx]==low)) and np.array_equal(crc(detail),header[:32]):
            result=detail.reshape(128,128)
            mode="full-if-crc"
    if result is None:
        spectrum=rfft(y,norm="ortho")
        a,hn,hs=high_read(spectrum,key)
        b,ln,ls=low_read(spectrum,key)
        result=straight_edges(a+b).repeat(8,0).repeat(8,1)
        mode=f"coarse {hn} {hs:.3f} {ln} {ls:.3f}"
    Image.fromarray((result*255).astype(np.uint8)).convert("1").save(out)
    return mode


if __name__=="__main__":
    print(extract(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])))
