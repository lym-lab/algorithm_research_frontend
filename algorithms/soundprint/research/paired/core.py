from pathlib import Path
import sys, os, json, random, hashlib
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=Path(os.getenv("LAB_ROOT",HERE.parent/"local-demo")).resolve()
sys.path.insert(0,str(HERE))
sys.path.append(str(ROOT))
os.environ["TORCH_HOME"]=str(ROOT/"assets/torch")
import backends as b
from full_weights import load14, digest, baseline

def setup(codec,device):
    os.chdir(ROOT)
    torch.set_num_threads(3)
    model,plan,sha=load14(ROOT,codec,device,local=device=="cpu")
    wm=ROOT/"full10/timbre-jan.pth.tar"
    if not wm.exists(): wm=HERE.parent/"overnight/timbre-jan.pth.tar"
    if digest(wm)!=plan["wm"]: raise ValueError("Timbre mismatch")
    t=b.Timbre(ROOT/"timbre-min",wm,device,num_bits=10)
    if any(p.requires_grad for p in t.decoder.parameters()) or t.decoder.training: raise ValueError("decoder not frozen")
    return model,t,plan,sha

def message(plan,name):
    rng=random.Random(str(plan["seed"])+"/"+name)
    return torch.tensor([[rng.randrange(2) for _ in range(10)]])

@torch.no_grad()
def real_pair(t,plan,src,split):
    assert digest(src)==dict(plan["files"][split])[src.name]
    dac=ROOT/"ljspeech-500/dac.pth"
    codec=plan["codec"]
    weight=dac if codec=="dac" else ROOT/"assets/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th"
    assert digest(weight)==plan["codec_sha"]
    compress=b.load_codec(codec,"cpu",dac)
    bits=message(plan,src.name)
    y=t.embed(b.load_audio(src),bits)
    x=compress(y)
    assert torch.equal(t.bits(x),t._hard_bits(t.decode_magnitude(t.magnitude(x))))
    return t.magnitude(x),t.magnitude(y),bits

def outputs(model,x):
    raw=model(x[:,:,:-1])
    restored=torch.cat((raw.clamp_min(0),x[:,:,-1:]),2)
    return raw,restored,torch.lerp(x,restored,0.25)

def objective(model,t,x,y,bits,weight,hard=0.):
    raw,_,blend=outputs(model,x)
    l1=F.l1_loss(raw,y[:,:,:-1])
    if not weight: return l1,l1,l1.new_zeros(())
    logits=t.decode_magnitude(blend).squeeze(1)
    losses=F.binary_cross_entropy_with_logits(logits,bits.float(),reduction="none")
    # The hardest bit can block an exact match. Optional ablation, off by default.
    dec=(1-hard)*losses.mean()+hard*losses.amax(dim=1).mean()
    return l1+weight*dec,l1,dec

def string(bits):
    return "".join(str(int(i)) for i in bits.flatten().tolist())

@torch.no_grad()
def assess(model,t,x,y,bits):
    raw,restored,blend=outputs(model,x)
    def code(v): return string(t._hard_bits(t.decode_magnitude(v)))
    return dict(target=string(bits),clean=code(y),direct=code(x),restored=code(restored),
                blend25=code(blend),l1=float(F.l1_loss(raw,y[:,:,:-1])))
