"""Bounded interface test only. No experimental checkpoint, no validation or test data.
Exercise the original HiFi-GAN V1 generator, MPD and MSD via the R16 GST class as
a *temporary interface fixture*, without any old learned parameters or style stretching.
"""
import json,sys,subprocess,random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import numpy as np
import torch, torchaudio
from torch import nn
from torch.nn import functional as F
from r16_train import GST
from paper_reuse import OUT, CACHE, inventory

V=Path("vendor/hifi-gan")
config=json.loads(Path(__file__).with_name("paper_protocol.json").read_bytes())
assert subprocess.check_output(['git','-C',str(V),'rev-parse','HEAD'],text=True).strip()==config['hifi_revision']
subprocess.run(['git','-C',str(V),'diff','--exit-code','HEAD','--','models.py','utils.py','config_v1.json'],check=True)
sys.path.insert(0,str(V.resolve()))
# utils imports matplotlib for plots only. No changes to the source, models, or loss helpers.
with patch.dict(sys.modules,{'matplotlib':MagicMock(),'matplotlib.pylab':MagicMock()}):
    import models as hifi
    assert Path(hifi.__file__).resolve()==(V/'models.py').resolve()
sys.path.pop(0)

def get_batch(ids,frames,emotion_ids=()):
    real=[]; features=[]
    for uid in ids:
        path=Path('runs/night/features')/(uid+'.npz') if uid in emotion_ids else CACHE/('lt_'+uid+'.npz')
        with np.load(path,allow_pickle=False) as z:
            x,b=z['x'],z['bn']
            n=min(b.shape[-1],x.shape[-1]//320)
            assert n>=frames
            start=(n-frames)//2
            real.append(x[:,start*320:(start+frames)*320])
            features.append(b[0,:,start:start+frames])
    return torch.from_numpy(np.stack(real)).cuda(),torch.from_numpy(np.stack(features)).cuda()

def run(mixed=False):
    if not __debug__:raise RuntimeError("Run without -O")
    torch.set_num_threads(3)
    torch.manual_seed(85)
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>6*2**30
    torch.cuda.reset_peak_memory_stats()
    h=SimpleNamespace(**json.loads((V/'config_v1.json').read_bytes()))
    # B5 has 256 features per 320 samples, style has 256 per utterance.
    # Four strides multiply to 320. Exact author upsampling kernels are unknown.
    h.upsample_rates=[10,8,2,2]
    h.upsample_kernel_sizes=[20,16,4,4]
    t=config["train"]
    assert t["batch"]==16 and t["optimizer"]=="Adam" and t["auxiliary_losses"]==[]
    _,index=inventory()
    ids=random.Random(85).sample(sorted(index),t["batch"])
    frames=26
    alt=Path('runs/alternative_corpora')
    sequences=[ids]
    emotion_ids=set()
    if mixed:
        import csv,hashlib
        manifest=alt/'train4.csv'
        audit=json.loads((alt/'inventory.json').read_bytes())
        assert hashlib.sha256(manifest.read_bytes()).hexdigest()==audit['train4_sha256']
        with manifest.open() as f:
            rows=list(csv.DictReader(f))
        rng=random.Random(85)
        def sample(dataset,n):
            return rng.sample([r['uid'] for r in rows if r['source']==dataset],n)
        rav,crema,lt=sample('rav',32),sample('crema',32),rng.sample(sorted(index),64)
        emotion_ids=set(rav+crema)
        assert len(emotion_ids)==64 and emotion_ids.isdisjoint(index)
        sequences=[lt[8*i:8*i+8]+rav[4*i:4*i+4]+crema[4*i:4*i+4] for i in range(8)]
    real,bn=get_batch(sequences[0],frames,emotion_ids)
    assert not bn.requires_grad
    voc=hifi.Generator(h)
    voc.conv_pre=nn.utils.weight_norm(nn.Conv1d(512,512,7,1,padding=3))
    voc=voc.cuda()
    style=GST().cuda()
    disc=nn.ModuleList([hifi.MultiPeriodDiscriminator(),hifi.MultiScaleDiscriminator()]).cuda()
    assert [len(d.discriminators) for d in disc]==[5,3]
    def adam(params):
        return torch.optim.Adam(params,lr=t['initial_lr'],betas=(h.adam_b1,h.adam_b2),foreach=False)
    od=adam(disc.parameters())
    og=adam(list(voc.parameters())+list(style.parameters()))
    bank=torchaudio.functional.melscale_fbanks(513,0,8000,80,16000,norm='slaney',mel_scale='slaney').T.cuda()
    window=torch.hann_window(1024,device='cuda')
    def mel(x):
        v=F.pad(x,(352,352),mode='reflect').squeeze(1)
        ft=torch.stft(v,1024,320,1024,window,center=False,return_complex=True)
        return (bank@(ft.abs().square()+1e-9).sqrt()).clamp_min(1e-5).log()
    def dloss(d):
        r,g,_,_=d(real,fake.detach())
        return hifi.discriminator_loss(r,g)[0]
    def gloss(d):
        _,g,fr,fg=d(real,fake)
        return hifi.generator_loss(g)[0]+hifi.feature_loss(fr,fg)
    # Measure an actual optimizer update on each branch. Discard parameters on exit.
    groups={'period':disc[0],'scale':disc[1],'generator':voc,'se':style.se,
            'gru':style.gru,'attention':style.attn}
    witness={k:next(net.parameters()) for k,net in groups.items()}
    witness['tokens']=style.tokens
    before={k:v.detach().clone() for k,v in witness.items()}
    history=[]
    for step,batch_ids in enumerate(sequences):
        if step:
            real,bn=get_batch(batch_ids,frames,emotion_ids)
        og.zero_grad(set_to_none=True)
        disc.requires_grad_(True)
        gold=mel(real)
        assert gold.shape==(16,80,frames)
        emb=style(gold)
        assert emb.shape==(16,256)
        fake=voc(torch.cat([bn,emb.unsqueeze(-1).expand(-1,-1,frames)],dim=1))
        assert fake.shape==real.shape==(16,1,frames*320)
        od.zero_grad(set_to_none=True)
        dl=sum(dloss(d) for d in disc)
        dl.backward()
        assert torch.isfinite(dl) and all(p.grad is None for p in style.parameters())
        od.step()
        od.zero_grad(set_to_none=True)
        disc.requires_grad_(False)
        ml=F.l1_loss(mel(fake),gold)
        gl=45*ml+sum(gloss(d) for d in disc)
        gl.backward()
        assert torch.isfinite(gl) and not bn.requires_grad
        og.step()
        history.append(dict(step=step+1,d=dl.item(),g=gl.item(),mel=ml.item()))
    delta={k:float((v.detach()-before[k]).abs().max()) for k,v in witness.items()}
    assert all(0<val<1. for val in delta.values()),delta
    report=dict(scope='one disposable engineering update, no quality or reproduction claims',
        hardware=torch.cuda.get_device_name(),gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
        gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
        source='LibriTTS train-clean-100 subset, R16 waveform and BN only',sample_ids=ids,
        batch=16,frames=frames,samples=frames*320,style='untrained R16 GST fixture; same center segment, no time stretch',
        hifi_revision=config['hifi_revision'],gan='V1; conv_pre=512 input, strides [10,8,2,2], kernels [20,16,4,4]',
        discriminator_counts=[5,3],optimizer='Adam',lr=t['initial_lr'],order=['D','G+style'],
        d_loss=dl.item(),g_loss=gl.item(),mel_l1=ml.item(),max_parameter_deltas=delta,
        limitations=['no ESD','no official evaluation','no author layer table','16kHz/320 Slaney mel and 26 frames for interface check only'])
    dest=OUT/'gan_probe.json'
    if mixed:
        report.update(scope='8 disposable updates for input compatibility only, not an ESD or quality result',
                      source='per batch 8 LibriTTS + 4 RAVDESS + 4 CREMA-D, temporary diagnostic mix',
                      sample_ids=sequences,history=history)
        dest=alt/'mixed_probe.json'
    print(dest,history,report['gpu_peak_allocated_mib'])
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mixed',action='store_true')
    run(parser.parse_args().mixed)
