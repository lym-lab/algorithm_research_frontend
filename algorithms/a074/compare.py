"""Interactive paired inference. Both players use the exact PCM decoded for scoring."""
import base64
import io
import time
import torch
import soundfile
from audio import bitstring
from audio_data import read, metrics
from model import RATE
import sync_frame as sync
import fade_frame as fade


def wav(x):
    buf=io.BytesIO()
    soundfile.write(buf,x.flatten().cpu().numpy(),RATE,format="WAV",subtype="PCM_16")
    return buf.getvalue()


def frame(x):
    if x.size(-1)<sync.N:
        raise ValueError("音频太短，请选择至少 11.34 秒的音乐。")
    return x[...,:sync.N]


def transform(y,k,profile,order):
    if abs(k)>sync.GUARD or profile not in ('clean',*fade.PROFILES) or order not in ('first','last'):
        raise ValueError("处理参数超出范围。")
    gain=fade.envelope(torch.arange(sync.N,device=y.device),profile)
    z=torch.roll(y*gain if order=='first' else y,k,-1)
    if k>0: z[...,:k]=0
    if k<0: z[...,k:]=0
    return z if order=='first' else z*gain


@torch.inference_mode()
def compare(net,x,msg,k,profile,order):
    start=time.perf_counter()
    x=frame(x)
    if float(x.abs().max())<1e-6:
        raise ValueError("首段为静音，请换一段音乐。")
    result={}
    for key,y in [('base',net.embed(x,msg).clamp(-1,1)),('combined',sync.embed(net,x,msg))]:
        audio=wav(transform(y,k,profile,order))
        z=read(io.BytesIO(audio)).to(x.device)
        if key=='combined':
            pred,lag,estimated=fade.extract(net,z)
            result['syncOnly']=bitstring(net.extract(z[...,sync.GUARD+lag:sync.N-sync.GUARD+lag]))
            result.update(lag=lag,profile=estimated)
        else:
            pred=net.extract(z)
        result[key]=dict(bits=bitstring(pred),snr=round(metrics(x,y,msg,pred)['snr_db'],2),
                         audio=base64.b64encode(audio).decode('ascii'))
    result['ms']=round((time.perf_counter()-start)*1000)
    return result
