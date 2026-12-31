"""Audio foundations. Ordinary Haar is not the paper's custom PC-DWT."""
import numpy as np
from scipy.signal.windows import blackman, flattop, gaussian, hamming, hann

def frame_audio(audio, window_length=512, hop_length=256):
    x=np.asarray(audio,dtype=np.float64)
    if x.ndim!=1 or not len(x): raise ValueError("Expected nonempty mono audio")
    if window_length<2 or not 1<=hop_length<=window_length: raise ValueError("Invalid frame parameters")
    pad=window_length
    padded=np.pad(x,(pad,pad))
    count=1+int(np.ceil((len(padded)-window_length)/hop_length))
    total=(count-1)*hop_length+window_length
    padded=np.pad(padded,(0,total-len(padded)))
    frames=np.lib.stride_tricks.sliding_window_view(padded,window_length)[::hop_length]
    return frames,{"original_samples":len(x),"pad":pad,"hop_length":hop_length,"window_length":window_length}

def analysis_window(length,mode="standard_flattop",alpha=None):
    if mode=="standard_flattop": return flattop(length,sym=True)
    windows = {"hann": hann, "hamming": hamming, "blackman": blackman}
    if mode in windows: return windows[mode](length, sym=True)
    if mode=="rectangular": return np.ones(length)
    if mode=="gaussian": return gaussian(length, std=length/6, sym=True)
    if mode=="paper_equation_2":
        if alpha is None:raise ValueError("Paper alpha is unspecified; an explicit value is required")
        return alpha-(1-alpha)*np.cos(2*np.pi*np.arange(length)/(length-1))
    raise ValueError("Unknown window interpretation")

def reconstruct(windowed_frames,window,metadata):
    frames=np.asarray(windowed_frames,dtype=np.float64)
    win=np.asarray(window,dtype=np.float64)
    hop=metadata["hop_length"]
    size=(len(frames)-1)*hop+len(win)
    out=np.zeros(size);weights=np.zeros(size)
    for i,frame in enumerate(frames):
        start=i*hop
        out[start:start+len(win)]+=frame*win
        weights[start:start+len(win)]+=win**2
    start=metadata["pad"];end=start+metadata["original_samples"]
    if np.any(weights[start:end]<1e-12):raise ValueError("Uncovered samples; window/hop cannot reconstruct safely")
    return out[start:end]/weights[start:end]

def haar_forward(frames):
    x=np.asarray(frames,dtype=np.float64)
    if x.shape[-1]%2:raise ValueError("Haar level 1 requires even frame length")
    return (x[...,::2]+x[...,1::2])/np.sqrt(2),(x[...,::2]-x[...,1::2])/np.sqrt(2)

def haar_inverse(approximation,detail):
    a=np.asarray(approximation);d=np.asarray(detail)
    if a.shape!=d.shape:raise ValueError("Coefficient shape mismatch")
    out=np.empty(a.shape[:-1]+(a.shape[-1]*2,),dtype=np.float64)
    out[...,::2]=(a+d)/np.sqrt(2);out[...,1::2]=(a-d)/np.sqrt(2)
    return out

def audio_metrics(original,processed,peak=1.0):
    x=np.asarray(original,dtype=np.float64);y=np.asarray(processed,dtype=np.float64)
    if x.shape!=y.shape or not x.size:raise ValueError("Signals must be aligned and nonempty")
    mse=float(np.mean((x-y)**2));power=float(np.mean(x*x))
    return {"mse":mse,"snr_db":float(10*np.log10(power/mse)) if mse else float("inf"),
            "psnr_db":float(10*np.log10(peak**2/mse)) if mse else float("inf")}

