from test import *
import subprocess,tempfile
def main():
    d=ROOT/'results'
    with tempfile.TemporaryDirectory() as tmp,open(d/'codec.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','kbps','clean_vs_input','protected_vs_input'])
        for i in range(1,4):
            x=load(d/f'{i}-in.wav')
            for rate in (24,48,96):
                vals=[]
                for typ in ['in','protect']:
                    mp=Path(tmp)/'a.mp3';out=Path(tmp)/'a.wav'
                    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(d/f'{i}-{typ}.wav'),'-b:a',f'{rate}k',str(mp)],check=True)
                    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(mp),str(out)],check=True)
                    vals.append(sim(x,load(out)))
                w.writerow([i,rate,*vals])
    audio=np.concatenate([np.r_[load(d/f'{j}-in.wav'),np.zeros(8000)] for j in [1,2,3]*4])
    save(d/'long-in.wav',audio)
    a=transcribe(load(d/'long-in.wav'));b=rewrite(a)
    save(d/'long-content.wav',anonymous(b))
    (d/'long.txt').write_text(f'{len(audio)/16000}s, {markers(a)} to {markers(b)}\n{a}\n\n{b}',encoding='utf8')
if __name__=='__main__':main()
