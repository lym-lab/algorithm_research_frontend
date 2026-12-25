"""128x128 residual-block codec with four public positions in each 8x8 block."""
import sys
from pathlib import Path

from PIL import Image
from scipy.io import wavfile
from budget_codec import choose, core, exact, np
from high_payload import stream
from point_estimators import estimate, local_midpoint, midpoint_values


def pixels(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    if a.shape!=(128,128) or not np.isin(a,[0,255]).all():
        raise ValueError("Expected a binary 128x128 image")
    return (a.ravel()==255)


def pcm(path):
    rate,a = wavfile.read(path)
    if a.dtype==np.int32 and not np.any(a & 65535):
        a = (a>>16).astype(np.int16)
    if rate!=44100 or a.shape!=(882000,) or a.dtype!=np.int16:
        raise ValueError("Expected losslessly PCM16-compatible mono 44.1 kHz / 20 s")
    return a.astype(float)


def positions(length):
    blocks = core.coordinates(length,"C")
    first = (blocks[:,0,0]%939//8)%8
    rows = (first[:,None]+2*np.arange(4))%8
    return blocks,blocks[np.arange(len(blocks))[:,None],rows,7].ravel()


def analyze(x):
    blocks,at = positions(len(x))
    proxy = x.copy()
    proxy[at] = np.clip(np.rint(core.predict_sites(np.pad(x,8,mode="edge"),at+8,8)),-32768,32767)
    _,res,_ = core.decompose(proxy,2)
    params = proxy[at],res[at],np.repeat(res[blocks].mean(axis=(1,2)),4)
    return at,params


def embed(host,logo,key,out):
    x = pcm(host)
    at,params = analyze(x)
    bits = pixels(logo)^stream(key)
    gap,z,o = choose(x,at,bits,params,1)
    out.write_bytes(core.quantized_wav(44100,x,at,np.where(bits,o,z)))
    return float(gap)


def extract(wav,key,out):
    y = pcm(wav)
    at,params = analyze(y)
    bits = exact(y[at],params,1)
    mode = "exact"
    if bits is None:
        bits = local_midpoint(y[at]-params[0],at)
        mode = "amplitude"
        spectrum = abs(np.fft.rfft(y))**2
        f = np.fft.rfftfreq(len(y),1/44100)
        hi = spectrum[(f>19000)&(f<20900)].mean()
        mid = spectrum[(f>2500)&(f<7000)].mean()
        if hi < 1e-4*mid:
            best = np.inf
            for cutoff,ratio in ((5000,None),(8000,None),(None,4),(None,8)):
                a = estimate(y,at,True,cutoff,ratio)
                centered = a-midpoint_values(a,at)
                loss = np.median(abs(abs(centered)/max(np.median(abs(centered)),1.)-1.))
                if loss<best:
                    best,bits,mode = loss,centered>0,f"filter-{cutoff or ratio}"
    Image.fromarray(((bits^stream(key))*255).astype(np.uint8).reshape(128,128)).convert("1").save(out)
    return mode


if __name__=="__main__":
    print(extract(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])))
