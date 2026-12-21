"""A074 Tables I and II. Run from project directory after fetch_esc.py."""
import hashlib,json,math,time
from pathlib import Path
import torch
from torch.nn.functional import pad
from audio_data import files,read,segment,message
from audio import load,bitstring
from model import distortion
from fetch_esc import CATS,DIR

root=Path("data/fma2200")
weights=Path("runs/night_2000/best.pt")
out=Path("runs/test100")
seed=151274
singles=["AWGN15","AWGN20",*CATS,"linear","quarter","log","echo1","shift16","shift32",
         "vol01","vol05","lowpass","resample","median"]
paper=dict(zip(singles,[95.20,97.79,99.97,99.99,99.99,99.31,99.99,99.98,99.44,99.86,99.99,
                       99.99,99.76,42.63,99.89,99.99,68.72,99.99,99.99],strict=True))
ops=["AWGN20","linear","echo2","shift32","vol01"]
refs=[[97.77,97.20,98.36,74.80,95.46],[96.68,99.97,99.91,76.44,99.96],
      [98.14,99.97,99.99,76.25,99.82],[68.75,70.81,70.36,46.60,72.72],[95.27,99.94,99.77,77.39,99.89]]
pairs={a+"+"+b:refs[i][j] for i,a in enumerate(ops) for j,b in enumerate(ops)}


def change(x,k):
    if k.startswith("AWGN"):return distortion(x,"gaussian",int(k[-2:]))
    if k in ("linear","log","quarter","half","exp"):
        t=torch.linspace(0,1,x.size(-1)//2,device=x.device)
        if k=="log":t=torch.log10(1+9*t)
        if k=="quarter":t=torch.sin(math.pi*t/2)
        if k=="half":t=.5-.5*torch.cos(math.pi*t)
        if k=="exp":t=t*2**(t-1)
        return x*torch.cat((t,t.flip(0)))
    if k=="echo1":return x+.2*pad(x[...,:-1000],(1000,0))
    if k=="echo2":return distortion(x,"echo")
    if k in ("shift16","shift32"):return distortion(x,"shift",int(k[5:])*1000)
    if k.startswith("vol"):return x*(.1 if k=="vol01" else .5)
    return distortion(x,k)


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    net,n=load(weights,"cuda")
    assert n==500000
    meta=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    test=[r for r in meta if r["split"]=="test"]
    assert len(test)==100
    for field in ("track","artist_id","sha256"):
        assert not ({r[field] for r in test}&{r[field] for r in meta if r["split"]!="test"})
    noises={c:files(DIR/c) for c in CATS}
    assert all(len(v)==40 for v in noises.values())
    out.mkdir(exist_ok=True,parents=True)
    payload=dict(seed=seed,model=hashlib.sha256(weights.read_bytes()).hexdigest(),
                 torch_version=str(torch.__version__),reference=paper,paired_reference=pairs)
    (out/"config.json").write_text(json.dumps(payload,indent=2))
    start=time.monotonic()
    with (out/"predictions.jsonl").open("w",encoding="utf8") as f:
        for i,row in enumerate(sorted(test,key=lambda r:r["track"])):
            path=root/"test"/(row["track"]+".mp3")
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
            torch.manual_seed(seed+i)
            x=segment(read(path),n).cuda()
            m=message(1,"cpu").cuda()
            y=net.embed(x,m).clamp(-1,1)
            snr=float(20*torch.log10(x.norm()/(x-y).norm()))
            assert math.isfinite(snr)
            inputs={"clean":y}
            env={}
            for k in singles+["half","exp"]:
                if k in CATS:
                    p=noises[k][i%40]
                    env[k]=p.name
                    z=read(p).cuda().repeat(1,1,3)[...,:n]
                    assert z.norm()>0
                    inputs[k]=distortion(y,"environment",20,z)
                else:inputs[k]=change(y,k)
            for a in ops:
                first=inputs[a] if a in inputs else change(y,a)
                for b in ops:inputs[a+"+"+b]=change(first,b)
            pred=torch.cat([net.extract(z) for z in inputs.values()])
            assert torch.isfinite(pred).all()
            bits={k:bitstring(v) for k,v in zip(inputs,pred.cpu())}
            result=dict(track=row["track"],genre=row["genre"],snr=snr,msg=bitstring(m),env=env,bits=bits)
            print(json.dumps(result),file=f,flush=True)
            if (i+1)%5==0:print(i+1,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":run()
