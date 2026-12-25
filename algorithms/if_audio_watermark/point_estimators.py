"""Fixed-site estimators retained from the paired receiver experiment."""
import numpy as np
from scipy.signal import welch, windows, butter, sosfreqz

def estimate(y,idx,filtered,cutoff=8000,decimation=None):
    width=4096
    hop=2048
    f=np.fft.rfftfreq(width,1/44100)
    h=np.ones_like(f,dtype=complex)
    if decimation:
        from scipy.signal import firwin, freqz
        taps=firwin(20*decimation+1,1/decimation,window=("kaiser",5.0))
        _,response=freqz(taps,worN=f,fs=44100)
        h=abs(response)**2
    elif filtered:
        _,h=sosfreqz(butter(6,cutoff,fs=44100,output="sos"),worN=f,fs=44100)
    taper=windows.tukey(width,.4)
    amplitudes=np.zeros(len(idx))
    padded=np.pad(y,(1024,4096),mode="reflect")
    for start in range(0,len(y),hop):
        center=(idx>=start)&(idx<start+hop)
        if not center.any():continue
        segment=padded[start:start+width]
        freq,power=welch(segment,fs=44100,nperseg=256,noverlap=128,average="median")
        w=1/np.maximum(np.interp(f,freq,power),max(power.max()*1e-9,1e-12))
        kernel=np.fft.irfft(abs(h)**2*w)
        obs=np.fft.irfft(np.fft.rfft(segment*taper)*h.conj()*w)/kernel[0]
        kernel/=kernel[0]
        inside=np.flatnonzero((idx>=start-1024)&(idx<start+3072))
        at=idx[inside]-start+1024
        gram=kernel[(at[:,None]-at)%width]
        gram.flat[::len(at)+1]+=.001
        coeff=np.linalg.solve(gram,obs[at])
        keep=center[inside]
        amplitudes[inside[keep]]=coeff[keep]
    return amplitudes

def midpoint_values(a,i):
    order=np.argsort(i)
    v=a[order]
    # Estimate the two keyed populations from nearby points on the time axis.
    neighborhood=np.lib.stride_tricks.sliding_window_view(np.pad(v,64,mode="reflect"),129)
    lo,hi=np.quantile(neighborhood,[.25,.75],axis=1)
    for _ in range(4):
        lower=neighborhood<(lo+hi)[:,None]/2
        lo=np.sum(neighborhood*lower,axis=1)/np.maximum(lower.sum(axis=1),1)
        hi=np.sum(neighborhood*(~lower),axis=1)/np.maximum((~lower).sum(axis=1),1)
    mid=np.empty(len(a),float)
    mid[order]=(lo+hi)/2
    return mid


def local_midpoint(a,i):
    return a > midpoint_values(a,i)
