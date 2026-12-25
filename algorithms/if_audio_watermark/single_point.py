"""Single-point engineering reproduction, 20 s mono PCM16, 64 by 64 watermark.
Generated from the local_gain experiment. Runtime dependencies: numpy, scipy, pillow.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

SIDE, BITS = 64, 4096
GRID = [1, *range(25, 4001, 25)]
GUARDED = ("guard", "guard_diag", "guard_flat")



def load_wav(path):
    rate, pcm = wavfile.read(path)
    if pcm.ndim != 1 or pcm.dtype != np.int16 or not len(pcm):
        raise ValueError("Expected a nonempty mono PCM16 WAV")
    return rate, pcm.astype(float)


def logo_bits(path):
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L"))
    if pixels.shape != (SIDE, SIDE) or not np.isin(pixels, [0,255]).all():
        raise ValueError("Expected a binary 64 x 64 image")
    return (pixels.ravel() == 255).astype(np.uint8)


def keystream(key):
    seed = hashlib.sha256(b"logistic/" + key.encode()).digest()
    x = (int.from_bytes(seed[:4], "big") + 0.5) / 2**32
    chaos = []
    for i in range(128 + BITS):
        x = 3.99 * x * (1 - x)
        if i >= 128:
            chaos.append(int(x >= 0.5))
    # With A,C,G,T = 00,01,10,11, base XOR equals two binary XORs.
    dna = hashlib.shake_256(b"dna/" + key.encode()).digest(BITS // 8)
    return np.array(chaos, dtype=np.uint8) ^ np.unpackbits(np.frombuffer(dna, np.uint8))


def decompose(samples, window_factor=2.5):
    """Return sum of extracted IMFs and final residue. Periodic boxcar preserves DC."""
    residue = samples.copy()
    modes = np.zeros_like(samples)
    for count in range(33):
        peaks = len(find_peaks(residue)[0])
        if peaks <= 1 or residue.std() <= 0.5:
            break
        if count == 32:
            break
        width = min(len(samples)-1, max(3, round(window_factor*len(samples)/peaks) | 1))
        h = residue.copy()
        for _ in range(10):
            mean = uniform_filter1d(h, size=width, mode="wrap")
            updated = h - mean
            sd = np.sum(mean**2) / max(np.sum(h**2), 1e-20)
            h = updated
            if sd <= 0.05:
                break
        residue -= h
        modes += h
    if np.max(np.abs(modes + residue - samples)) > 1e-6:
        raise ArithmeticError("IF reconstruction mismatch in PCM units")
    return modes, residue, count


def coordinates(size,order):
    q = math.isqrt(size)
    side = q//8
    ids = np.arange(BITS)*side**2//BITS
    row,col = np.unravel_index(ids,(side,side),order=order)
    rr = row[:,None,None]*8 + np.arange(8)[None,:,None]
    cc = col[:,None,None]*8 + np.arange(8)[None,None,:]
    return rr*q+cc if order=="C" else cc*q+rr


def save_png(path,bits):
    Image.fromarray((bits.astype("uint8")*255).reshape(64,64)).convert("1").save(path)


def predict_sites(y,idx,radius=4):
    # Train each interpolation filter on adjacent *unmodified* waveform samples.
    # Align 4 left and 4 right samples; drop training rows touching an embedding site.
    marked=np.zeros(len(y),bool)
    marked[idx]=True
    span=np.arange(-32*radius,32*radius+1)
    candidates=np.r_[np.arange(-radius,0),np.arange(1,radius+1)]
    pred=np.empty(len(idx))
    for j,i in enumerate(idx):
        offsets=candidates[~marked[i+candidates]]
        rows=i+span
        rows=rows[(rows>=radius)&(rows<len(y)-radius)]
        rows=rows[~marked[rows] & ~marked[rows[:,None]+offsets].any(axis=1)]
        near=i+offsets
        if marked[near].any() or len(rows)<16:
            pred[j]=(4*(y[i-1]+y[i+1])-y[i-2]-y[i+2])/6
            continue
        X=y[rows[:,None]+offsets]
        center=X.mean(axis=0)
        X-=center
        gram=X.T@X
        gram.flat[::len(offsets)+1]+=max(1,np.trace(gram)*1e-6/len(offsets))
        b=np.linalg.solve(gram,X.T@(y[rows]-y[rows].mean()))
        pred[j]=y[rows].mean()+(y[near]-center)@b
    return pred


def pair(host_at_site,res_at_site,eta,g,rule):
    t=np.floor(eta*(.03*g)**2)/4
    if rule=="pre_round":
        t=np.rint(t)
    # Recombine as x + (modified residue - original residue). An untouched
    # integer sample stays exactly integer under all rounding conventions.
    z=host_at_site+(np.minimum(-abs(t),res_at_site)-res_at_site)
    o=host_at_site+(np.maximum(t,res_at_site)-res_at_site)
    if rule=="outward":return np.floor(z),np.ceil(o)
    quant={"nearest":np.rint,"pre_round":np.rint,"floor":np.floor,"ceil":np.ceil,
           "trunc":np.trunc,"away":lambda v:np.sign(v)*np.floor(abs(v)+.5)}[rule]
    return quant(z),quant(o)


def quantized_wav(rate,x,idx,v):
    y=x.astype("<i2")
    y[idx]=v.astype("<i2")
    buf=io.BytesIO()
    wavfile.write(buf,rate,y)
    return buf.getvalue()


def sites(x,method):
    n=BITS
    local=method in ("within","top3","diagonal","top3_diagonal")
    if local:
        blocks=coordinates(len(x),"C")
    else:
        q=math.isqrt(len(x))
        side=q//8
        u,v=np.divmod(np.arange(side**2),side)
        blocks=(8*u[:,None,None]+np.arange(8)[None,:,None])*q+8*v[:,None,None]+np.arange(8)
    ranked_local=method=="rank_within" or method in GUARDED
    if local or ranked_local:
        rows=np.arange(3 if method.startswith("top3") else 8)
        cols=(rows+4)%8 if "diagonal" in method or method=="guard_diag" else np.full(len(rows),7)
        candidate_sites=blocks[:,rows,cols]
        centers=candidate_sites.ravel()
    else:
        centers=blocks[:,2,7]
    # Replace ALL possible write sites before scoring any candidate.
    # Candidates never occur within two samples of one another.
    ordered=np.sort(centers)
    assert ordered[0]>=2 and ordered[-1]+2<len(x) and np.diff(ordered).min()>2
    proxy=x.copy()
    i=centers
    proxy[i]=np.rint((4*(x[i-1]+x[i+1])-x[i-2]-x[i+2])/6)
    radius=36 if method in GUARDED else 19
    radii=np.r_[np.arange(-radius,0),np.arange(1,radius+1)]
    j=np.clip(i[:,None]+radii,2,len(x)-3)
    innovation=abs(proxy[j]-(4*(proxy[j-1]+proxy[j+1])-proxy[j-2]-proxy[j+2])/6)
    rough=np.quantile(innovation,.95 if method in GUARDED else .8,axis=1)+1
    if local or ranked_local:
        grid=rough.reshape(candidate_sites.shape)
        k=np.argmin(grid,axis=1)
        idx=candidate_sites[np.arange(len(blocks)),k]
        if local:return blocks,idx
        centers=idx
        rough=grid[np.arange(len(blocks)),k]
    _,proxy_r,_=decompose(proxy,2)
    score=abs(proxy_r[blocks].mean(axis=(1,2)))/rough
    if method=="guard_flat":
        # Favor low prediction error when the residual magnitude is already large.
        score=np.sqrt(abs(proxy_r[blocks].mean(axis=(1,2))))/rough
    if method=="group":
        # Allocate three widely separated nonoverlapping blocks to each bit.
        candidates=np.arange(3*n).reshape(3,n)
        chosen=candidates[np.argmax(score[candidates],axis=0),np.arange(n)]
    else:
        chosen=np.sort(np.argsort(-score,kind="stable")[:n])
    return blocks[chosen],centers[chosen]


def analysis(x):
    blocks,i=sites(x,"rank_within")
    p=predict_sites(np.pad(x,24,mode="edge"),i+24,24)
    h=x.copy()
    h[i]=np.clip(np.rint(p),-32768,32767)
    _,r,_=decompose(h,2)
    return i,h[i],r[i],r[blocks].mean(axis=(1,2))


def levels(h,s,eta):
    next_z=np.zeros_like(h)
    next_o=np.zeros_like(h)
    next_g=np.zeros(len(h),dtype=int)
    for g in reversed(GRID):
        z,o=pair(h,s,eta,g,"floor")
        z,o=np.clip(z,-32768,32767),np.clip(o,-32768,32767)
        distinct=z!=o
        next_z[distinct]=z[distinct]
        next_o[distinct]=o[distinct]
        next_g[distinct]=g
        use=(~distinct)&(next_g>g)
        z[use]=next_z[use]
        o[use]=next_o[use]
        yield g,z,o,use,next_g


def embed(path,image,key,output):
    rate,x=load_wav(path)
    if rate!=44100 or len(x)!=882000:
        raise ValueError("Expected 20 s of mono 44.1 kHz PCM16")
    i,h,s,eta=analysis(x)
    cipher=logo_bits(image)^keystream(key)
    budget=(x@x)*10**-3.7
    for g,z,o,changed,block_g in levels(h,s,eta):
        if np.any(z==o):
            continue
        values=np.where(cipher,o,z)
        if np.sum((values-x[i])**2)<budget:
            output.write_bytes(quantized_wav(rate,x,i,values))
            return dict(base_g=g,adjusted_blocks=int(changed.sum()),max_g=int(block_g.max()))
    raise ValueError("No collision-free setting fits the original-input SNR budget")


def extract(path,key,output):
    rate,y=load_wav(path)
    if rate!=44100 or len(y)!=882000:
        raise ValueError("Expected 20 s of mono 44.1 kHz PCM16")
    i,h,s,eta=analysis(y)
    best=np.inf
    for _,z,o,_,_ in levels(h,s,eta):
        if np.any(z==o):
            continue
        dz,do=abs(y[i]-z),abs(y[i]-o)
        loss=np.minimum(dz,do).sum()
        if loss<best:
            best,raw=loss,do<dz
        if loss==0:
            break
    if not np.isfinite(best):
        raise ValueError("No distinguishable blind branch candidates")
    save_png(output,raw^keystream(key))



if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="mode",required=True)
    writer=modes.add_parser("embed")
    for name in ("host","logo","key","output"):
        writer.add_argument(name)
    reader=modes.add_parser("extract")
    for name in ("marked","key","output"):
        reader.add_argument(name)
    args=cli.parse_args()
    if args.mode=="embed":
        print(json.dumps(embed(args.host,args.logo,args.key,Path(args.output))))
    else:
        extract(args.marked,args.key,Path(args.output))
