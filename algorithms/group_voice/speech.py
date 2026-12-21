import ctypes as c,json,re,os
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
def load(p):
    sr,x=wavfile.read(p)
    if x.dtype.kind=='u': x=(x.astype(float)-128)/128
    if x.dtype.kind=='i': x=x.astype(float)/2**(x.dtype.itemsize*8-1)
    if x.ndim>1:x=x.mean(1)
    if sr!=16000:x=resample_poly(x,16000,sr)
    return np.clip(x,-1,1).astype('float32')
def pcm(x):return np.rint(np.clip(x,-1,1)*32767).astype('<i2')
def save(p,x):wavfile.write(p,16000,pcm(x))
@lru_cache(None)
def engine():
    import espeakng_loader as e
    lib=e.load_library()
    rate=lib.espeak_Initialize(2,0,str(e.get_data_path()).encode(),0)
    if rate<=0:raise RuntimeError('eSpeak NG initialization failed')
    return lib,rate
def say(text,voice='en-us',pitch=50,speed=155):
    lib,sr=engine()
    parts=[]
    @c.CFUNCTYPE(c.c_int,c.POINTER(c.c_short),c.c_int,c.c_void_p)
    def collect(buf,n,events):
        if buf and n:parts.append(c.string_at(buf,n*2))
        return 0
    lib.espeak_SetSynthCallback(collect)
    if lib.espeak_SetVoiceByName(voice.encode()):raise ValueError(voice)
    lib.espeak_SetParameter(1,speed,0)
    lib.espeak_SetParameter(3,pitch,0)
    raw=text.encode()
    lib.espeak_Synth(raw,len(raw)+1,0,1,0,1,None,None)
    lib.espeak_Synchronize()
    x=np.frombuffer(b''.join(parts),dtype='<i2').astype(float)/32768
    if not len(x):raise ValueError('empty text')
    return resample_poly(x,16000,sr).astype('float32')
@lru_cache(None)
def model():
    import vosk
    vosk.SetLogLevel(-1)
    return vosk.Model(str(ROOT/'vosk-model-small-en-us-0.15'))
def transcribe(x):
    from vosk import KaldiRecognizer
    r=KaldiRecognizer(model(),16000)
    out=[]
    for i in range(0,len(x),4000):
        if r.AcceptWaveform(pcm(x[i:i+4000]).tobytes()):out.append(json.loads(r.Result())['text'])
    out.append(json.loads(r.FinalResult())['text'])
    return ' '.join(t for t in out if t).strip()
def rewrite(t):
    for a,b in [(r'\b(you know|i mean|basically|actually|um|uh|honestly)\b[, ]*',''),(r'\bi would like to\b','I want to'),(r'\bwe are going to\b','we will'),(r'\b(my name is|i am called) [a-z]+\b','my name is private'),(r'\b[\w.+-]+@[\w.-]+','private email'),(r'\d{5,}','private number'),(r'\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)\s+){4,}(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)\b','private number')]:
        t=re.sub(a,b,t,flags=re.I)
    return ' '.join(t.split())
def anonymous(t):
    # eSpeak first converts the text to phonemes. A fixed synthetic voice replaces the original speaker.
    return say(t,'en+f3',65,150)
if __name__=='__main__':
    for t in ['You know, I would like to go to the park tomorrow. Actually, we are going to meet at the station.','I mean, the meeting starts at ten. You know, we can take the train.','Honestly, I would like to read a book. Basically, we are going to stay at home.']:
        x=say(t)
        a=transcribe(x)
        print(t,a,rewrite(a),transcribe(anonymous(a)))
