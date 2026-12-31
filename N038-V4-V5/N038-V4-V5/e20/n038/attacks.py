"""Reproducible test-only signal attacks; no use of labels for alignment."""
from pathlib import Path
import math,subprocess,tempfile,shutil
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import butter,sosfiltfilt,resample_poly,stft,istft

def _mono(audio):
    x=np.asarray(audio,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError("Finite mono audio required")
    return x

def lowpass(audio,cutoff_hz,sample_rate=16000,order=4):
    x=_mono(audio)
    if not 0<cutoff_hz<sample_rate/2 or order<1:raise ValueError("Invalid filter")
    return sosfiltfilt(butter(order,cutoff_hz,fs=sample_rate,output="sos"),x)

def time_stretch(audio,rate,n_fft=512,hop=128):
    """Phase-vocoder time scale; rate>1 is faster. Output length round(N/rate).
    Algorithm choice: spectral phase propagation; not simple pitch-changing resample.
    """
    x=_mono(audio)
    if not np.isfinite(rate) or rate<=0 or len(x)<n_fft:raise ValueError("Invalid stretch input")
    if rate==1:return x.copy()
    _,_,d=stft(x,nperseg=n_fft,noverlap=n_fft-hop,boundary="zeros",padded=True)
    steps=np.arange(0,d.shape[1]-1,rate)
    out=np.zeros((d.shape[0],len(steps)),complex)
    advance=2*np.pi*hop*np.arange(d.shape[0])/n_fft
    phase=np.angle(d[:,0])
    for k,t in enumerate(steps):
        j=int(t);frac=t-j
        magnitude=(1-frac)*np.abs(d[:,j])+frac*np.abs(d[:,j+1])
        out[:,k]=magnitude*np.exp(1j*phase)
        delta=np.angle(d[:,j+1])-np.angle(d[:,j])-advance
        delta-=2*np.pi*np.round(delta/(2*np.pi));phase+=advance+delta
    _,y=istft(out,nperseg=n_fft,noverlap=n_fft-hop,boundary=True)
    target=max(1,round(len(x)/rate))
    return np.pad(y,(0,max(0,target-len(y))))[:target]

def mp3(audio,bitrate_kbps,sample_rate=16000,ffmpeg=None):
    x=_mono(audio)
    executable=ffmpeg or shutil.which("ffmpeg")
    if not executable:raise RuntimeError("ffmpeg is not installed; MP3 attack unavailable, no proxy applied")
    if bitrate_kbps not in (32,48,64,96,128,192,256,320):raise ValueError("Unsupported bitrate")
    with tempfile.TemporaryDirectory(prefix="n038_mp3_") as directory:
        base=Path(directory);wavfile.write(base/"input.wav",sample_rate,np.clip(np.floor(x*32768),-32768,32767).astype("<i2"))
        for args in [
            ["-i",str(base/"input.wav"),"-codec:a","libmp3lame","-b:a",f"{bitrate_kbps}k",str(base/"attack.mp3")],
            ["-i",str(base/"attack.mp3"),"-ar",str(sample_rate),"-ac","1",str(base/"decoded.wav")]]:
            r=subprocess.run([str(executable),"-nostdin","-hide_banner","-loglevel","error","-y",*args],capture_output=True,text=True)
            if r.returncode:raise RuntimeError(r.stderr)
        sr,y=wavfile.read(base/"decoded.wav");y=y.astype(float)/32768
    if sr!=sample_rate:raise ValueError("Codec returned wrong sample rate")
    # Do not use payload truth for delay correction; codec delay remains measurable.
    return y

