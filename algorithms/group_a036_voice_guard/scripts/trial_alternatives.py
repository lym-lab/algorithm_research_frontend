"""Offline refinement using only the VC model and disjoint enrollment contents."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf
from vguard.masking import MaskingProjection
from vguard.staged_recovery import NativeFeatures
from vguard.recovery import constrain_delta
from vguard.vc.adainvc import get_spectrograms,normalize
from vguard.vc.adainvc import convert
from vguard.asv import embed_wav
from vguard.run_state import utterance_seed
from vguard.staged_recovery import staged_recover


def output_feedback(model, pp, attr, ecapa, reg, own, crop, previous, theta, peak, *, relax_db=0.):
    from vguard.feedback import output_feedback as optimize
    contents, _, _ = prototypes(model, pp, attr, next(model.parameters()).device)
    return optimize(model, pp, attr, ecapa, reg, own, crop, previous, theta, peak,
                    relax_db=relax_db, contents=contents)


def screen(u,model,config,attr,full,l,r,previous,theta,peak,ecapa,target,profile='screen'):
    pp=config['preprocess'];sr=pp['sample_rate'];device=next(model.parameters()).device
    crop=full[l:r];owner=u[:4]
    with np.load('outputs/registry.npz') as package:
        own=list(package['names']).index(owner);reg=package['embeddings']
    reg=reg/np.linalg.norm(reg,axis=1,keepdims=True)
    def margin(path):
        wave,s=sf.read(path,dtype='float32');v=embed_wav(ecapa,wave,s)
        sims=reg@v/np.linalg.norm(v)
        return float(sims[own]-np.delete(sims,own).max())
    def assess(label,signal):
        data=full.copy();data[l:r]=signal
        wav=target/(label+'.wav');sf.write(wav,data,sr,subtype='PCM_16')
        keep=margin(wav);scores=[]
        for probe in ('p226_007','p227_008'):
            file=target/(label+'_'+probe+'.wav')
            convert(model,config,attr,str(Path('data/VCTK22')/probe[:4]/(probe+'.wav')),str(wav),str(file),device)
            scores.append(margin(file))
        return dict(keep=keep,probes=scores,value=float(.6*max(scores)+.4*np.mean(scores)))
    record={'original':assess('original',previous)}
    winner='original';best=previous
    if profile=='feedback':
        if max(record['original']['probes'])>-.035:
            trial=output_feedback(model,pp,attr,ecapa,reg,own,crop,previous,theta,peak)
            alt=assess('feedback',trial);record['feedback']=alt
            if alt['keep']>max(0.,record['original']['keep']-.12) and alt['value']<record['original']['value']-.02:
                best=trial;winner='feedback'
        return best,dict(selected=winner,candidates=record)
    if max(record['original']['probes'])>-.035:
        parent=json.loads(Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json').read_text())
        with np.load(parent['native_target_bank']) as bank:
            centers=bank['exemplars'].mean(1);names=list(bank['names'])
        own_center=centers[names.index(owner)];mu=centers.mean(0)
        far=centers[np.linalg.norm(centers-own_center,axis=1).argmax()]
        for label,vec in [('opposite',mu+1.5*(mu-own_center)),('far',far)]:
            torch.manual_seed(utterance_seed(20261212,u+label))
            trial,_=staged_recover(model,crop,vec[None],[],theta,peak,attr,pp,
                                   strong_steps=150,conceal_steps=100,final_snr_db=20.)
            trialscore=assess(label,trial);record[label]=trialscore
            if (trialscore['keep']>max(0.,record['original']['keep']-.12) and
                    trialscore['value']<record[winner]['value']-.035):
                best=trial;winner=label
    return best,dict(selected=winner,candidates=record)


@torch.no_grad()
def prototypes(model, pp, attr, device):
    contents=[]
    for u in ('p238_013','p236_016','p240_019'):
        mel,_=get_spectrograms(str(Path('data/VCTK22')/u[:4]/(u+'.wav')),**pp)
        contents.append(model.content_encoder(torch.tensor(normalize(mel,attr),device=device).T[None])[0])
    parent=json.loads(Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json').read_text())
    with np.load(parent['native_target_bank']) as data:
        return contents,dict(zip(data['names'],torch.tensor(data['exemplars'],device=device).mean(1))),parent['target_map']


def alternative(name,u,model,crop,previous,theta,peak,attr,pp):
    if name not in ('multivoice','push'):raise ValueError(name)
    device=next(model.parameters()).device
    x=torch.as_tensor(crop,device=device);d=torch.as_tensor(previous,device=device)-x
    features=NativeFeatures(pp,attr).to(device)
    proj=MaskingProjection(theta,peak,**{k:pp[k] for k in ('n_fft','hop_length','win_length')},margin_db=0.).to(device)
    def enc(w):return model.speaker_encoder(features(w))
    if name=='push':
        with torch.no_grad():
            own=enc(x)
            initial=enc(x+d)-own
            denom=initial.square().sum().clamp_min(1e-6)
        def score(z):
            change=enc(z)-own
            return (.65*change.square().sum()+.35*(change*initial).sum())/denom
        best=1.;chosen=previous
        d.requires_grad_(True);opt=torch.optim.Adam([d],lr=.00032)
        for i in range(100):
            opt.zero_grad(set_to_none=True)
            (-score(x+d)).backward();opt.step()
            with torch.no_grad():
                d.copy_(constrain_delta(d,x,proj,20.,.1))
                if (i+1)%25:continue
                v=d.detach()
                for _ in range(30):v=constrain_delta(v,x,proj,20.,.1)
                value=float(score(torch.floor((x+v)*32768)/32768))
                if value>best:
                    best=value;chosen=(x+v).cpu().numpy()
        return chosen
    contents,bank,targets=prototypes(model,pp,attr,device)
    def timbre(embedding):
        # Pool channel means and deviations on outputs for three held-out training phrases.
        decoded=[model.decoder(content,embedding) for content in contents]
        return torch.cat([torch.cat([a.mean(-1),a.std(-1)],dim=1) for a in decoded])
    with torch.no_grad():
        own=enc(x);target=bank[targets[u[:4]]][None]
        clean=timbre(own);desired=timbre(target)
        scale=(clean-desired).square().mean(-1).clamp_min(1e-6)
        initial=enc(x+d)
    def loss(e):
        result=timbre(e)
        errors=((result-desired).square()-.35*(result-clean).square()).mean(-1)/scale
        return .2*torch.logsumexp(errors/.2,dim=0)+.15*F.mse_loss(e,target)/F.mse_loss(own,target).clamp_min(1e-6)
    with torch.no_grad():best=float(loss(initial))
    selected=previous
    d.requires_grad_(True);optimizer=torch.optim.Adam([d],lr=.00022)
    for step in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss(enc(x+d)).backward();optimizer.step()
        with torch.no_grad():
            d.copy_(constrain_delta(d,x,proj,20.,.1))
            if (step+1)%20==0:
                test=d.detach()
                for _ in range(30):test=constrain_delta(test,x,proj,20.,.1)
                score=float(loss(enc(torch.floor((x+test)*32768)/32768)))
                if score<best:
                    selected=(x+test).cpu().numpy();best=score
    return selected
