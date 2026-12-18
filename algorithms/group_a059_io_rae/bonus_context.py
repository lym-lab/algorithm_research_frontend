"""Hold the private phrase and alias fixed; vary available context on each side."""
import csv,zlib
from bonus_flac import pack,recover
from bounded_alias_recovery import _samples,_pack_predictive,HEADER,REGION,TAG
from spoken_alias import _pcm16,replace,unpack
from evaluate_real_aliases import DATA,read,DEMO_PASSWORD
from audio_privacy import interval_frames,decode_wav

def run():
    with (DATA/"bonus/context_plus.csv").open("x",encoding="utf-8",newline="") as f:
        for index,item in enumerate(read(DATA/"real_ranked/plan.json")):
            key=item["id"]
            name=key+".wav"
            raw=(DATA/item["cohort"]/name).read_bytes()
            alias=(DATA/"real_ranked"/name).read_bytes()
            a,b=interval_frames(decode_wav(raw),item["start"],item["end"])
            x=_samples(raw)
            patch=x[a:b]
            base=len(zlib.compress(patch.tobytes(),9))
            pred=min(base,len(_pack_predictive(patch)))
            for limit in (500,1000,2000,0):
                lo=max(0,a-limit*16) if limit else 0
                hi=min(len(x),b+limit*16) if limit else len(x)
                short=_pcm16(16000,x[lo:hi])
                # Floor/ceil boundaries must map back to the same original samples.
                start=f"{((a-lo)*1000000+15999)//16000/1e6:.6f}"
                end=f"{((b-lo)*1000000//16000)/1e6:.6f}"
                exact,info=replace(short,alias,start,end,DEMO_PASSWORD)
                assert (info["first"],info["last"])==(a-lo,b-lo)
                public,_=unpack(exact)
                blob=pack(exact)
                assert recover(blob,DEMO_PASSWORD)==short
                improved,_=replace(short,alias,start,end,DEMO_PASSWORD,predictive=True)
                optimized=pack(improved)
                assert recover(optimized,DEMO_PASSWORD)==short and unpack(improved)[0]==public
                if not limit:
                    (DATA/"bonus/optimized").mkdir(exist_ok=True)
                    (DATA/"bonus/optimized"/(key+".flac")).write_bytes(optimized)
                frames=len(_samples(public))
                def bits(n):
                    return ((HEADER.size+REGION.size+TAG+n)*8+frames-1)//frames
                row=dict(id=key,limit_ms=limit,frames=frames,private_frames=b-a,raw_bits=bits(base),
                         pred_bits=bits(pred),public=len(public),flac=len(blob),riff=len(exact),optimized=len(optimized),exact=True)
                if index==0 and limit==500:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
if __name__=="__main__":
    run()
