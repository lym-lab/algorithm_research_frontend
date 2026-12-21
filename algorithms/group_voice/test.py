from speech import *
from protect import *
from scipy.signal import correlate
import csv
cases=['I mean, the meeting starts at ten. You know, we can take the train.','You know, I would like to go to the park tomorrow. Actually, we are going to meet at the station.','Honestly, I would like to read a book. Basically, we are going to stay at home.']
def sim(a,b):return round(float(vec(a)@vec(b)),4)
def snr(a,b):return round(float(10*np.log10(np.sum(a*a)/np.sum((a-b)**2))),2)
def markers(t):return len(re.findall(r'\b(you know|i mean|basically|actually|um|uh|honestly)\b',t,re.I))
def run():
    d=ROOT/'results';d.mkdir(exist_ok=True)
    with open(d/'measure.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['sample','seconds','snr_db','noise_cos','protected_cos','new_voice_cos','markers_in','markers_out','reference','asr','rewrite','reheard_voice'])
        for i,t0 in enumerate(cases,1):
            p=str(d/str(i))
            save(p+'-in.wav',say(t0))
            x=load(p+'-in.wav')
            a=transcribe(x);b=rewrite(a)
            save(p+'-voice.wav',anonymous(a));save(p+'-content.wav',anonymous(b))
            save(p+'-protect.wav',defend(x))
            y=load(p+'-protect.wav');z=load(p+'-voice.wav')
            noise=np.random.default_rng(i).permutation(y-x)
            row=[i,round(len(x)/16000,2),snr(x,y),sim(x,x+noise),sim(x,y),sim(x,z),markers(a),markers(b),t0,a,b,transcribe(z)]
            print(row,flush=True);w.writerow(row)
    for n in ('human_1','libri_2'):
        x,y=[load(ROOT/'samples'/f'{n}_{k}.wav') for k in ('source','protected')]
        k=correlate(x,y,'valid').argmax()
        x=x[k:k+len(y)]
        print(n,k,len(y),snr(x,y),sim(x,y),flush=True)
if __name__=='__main__':run()
