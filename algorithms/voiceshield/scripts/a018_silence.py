"""Plan B: mask before embedding. Competing SDR hypotheses, no assumed direction for BER/confidence."""
from decode_a018 import ROOT,load_model,encode_aligned,decode_checked
import csv, time, hashlib, json
import numpy as np
import soundfile as sf

MESSAGE=[20,26,12,15,66]
SOURCE=ROOT/'projects/silentcipher/examples/colab/test.wav'
KINDS=('start','middle','end','distributed')

def mask(n,p,k):
    length=n*p//100
    m=np.zeros(n,dtype=bool)
    if k=='distributed':
        for j in range(5):
            a=j*n//5+(n//5-length//5)//2
            m[a:a+length//5]=True
    else:
        a={'start':0,'middle':(n-length)//2,'end':n-length,'base':0}[k]
        m[a:a+length]=True
    assert m.sum()*100==p*n
    return m

def decode(net,wav,sr):
    raw=decode_checked(net,wav,sr)
    if not raw['status']:return ('invalid' if raw.get('invalid_candidate') else 'none'),'',None
    msg=list(map(int,raw['messages'][0]))
    return ('exact' if msg==MESSAGE else 'other'),' '.join(map(str,msg)),float(raw['confidences'][0])

def main():
    orig,sr=sf.read(SOURCE,dtype='float32');assert orig.shape==(480000,) and sr==32000
    root=ROOT/'results/A018/silence'/str(time.time_ns());root.mkdir(parents=True)
    print(root.relative_to(ROOT),flush=True)
    net=load_model()
    assert net.sr==44100 and net.config.message_sdr==47
    (root/'plan.json').write_text(json.dumps(dict(message=MESSAGE,source=SOURCE.name,sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),model_rate=net.sr,target_sdr=47,distributed='5 equal 3s blocks; centered zero interval in each',timing='pre-embedding',threshold=None),indent=2),encoding='utf8')
    with (root/'measurements.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('percent placement zero_percent input_power residual_power sdr_db control control_msg control_confidence recovery recovered_msg confidence errors ber'.split())
        for p in range(0,81,10):
            for k in KINDS if p else ('base',):
                x=orig.copy();x[mask(len(x),p,k)]=0
                control=decode(net,x,sr)
                y,sdr,_=encode_aligned(net,x,sr,MESSAGE)
                power=float(np.mean(x.astype(float)**2));res=float(np.mean((y.astype(float)-x)**2))
                assert abs(10*np.log10(power/res)-sdr)<1e-4
                file=root/f'{p:02}_{k}.wav';sf.write(file,y,sr,subtype='PCM_16')
                saved,r=sf.read(file,dtype='float32');assert r==sr and saved.shape==x.shape
                status,msg,confidence=decode(net,saved,sr)
                errors=sum((a^int(b)).bit_count() for a,b in zip(MESSAGE,msg.split())) if msg else None
                w.writerow([p,k,100*np.mean(x==0),power,res,sdr,*control,status,msg,confidence,errors,errors/40 if errors is not None else None]);f.flush()
            print('Completed',p,flush=True)

if __name__=='__main__':main()
