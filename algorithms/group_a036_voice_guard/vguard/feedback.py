"""Shared optimization for offline trials and online protection."""
import torch
from torch.nn import functional as F
from .masking import MaskingProjection
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


def output_feedback(model,pp,attr,ecapa,reg,own,crop,previous,theta,peak,*,relax_db=0.,contents,peak_limit=.1):
    from vguard.joint_recovery import WaveformReconstructor, SurrogateSpeaker, identity_margin
    device=next(model.parameters()).device
    x=torch.as_tensor(crop,device=device)
    d=(torch.as_tensor(previous,device=device)-x).requires_grad_(True)
    proj=MaskingProjection(theta,peak,**{k:pp[k] for k in ('n_fft','hop_length','win_length')},margin_db=0.).to(device)
    proj.limit.mul_(10**(relax_db/20))
    features=NativeFeatures(pp,attr).to(device)
    speaker=SurrogateSpeaker(ecapa,pp['sample_rate']).to(device)
    bank=torch.as_tensor(reg,dtype=torch.float32,device=device)
    # Use 8 proxy phase iterations here; the screening and test conversions retain 100.
    synthesis=WaveformReconstructor(dict(pp,n_iter=8),attr,gradient_iterations=1).to(device)
    opt=torch.optim.Adam([d],lr=.00018 if not relax_db else .00038)
    with torch.no_grad():
        ref=speaker(x);base=model.speaker_encoder(features(x));offset=model.speaker_encoder(features(x+d))-base
        norm=offset.square().sum().clamp_min(1e-8)
    for step in range(60):
        opt.zero_grad(set_to_none=True)
        emb=model.speaker_encoder(features(x+d))
        v=speaker(synthesis(model.decoder(contents[step%len(contents)],emb)))
        margin=identity_margin(v,bank,own).mean()
        loss=.1*F.softplus((margin+.15)/.1)+.45*(v@bank[own]).mean()
        loss=loss+.25*F.relu(.9-((emb-base)*offset).sum()/norm)
        if step%3==0:
            loss=loss+2*F.relu(.94-(speaker(x+d)*ref).sum())
        loss.backward()
        if not torch.isfinite(d.grad).all():raise ValueError('Nonfinite output gradient')
        opt.step()
        with torch.no_grad():d.copy_(constrain_delta(d,x,proj,20.-relax_db,peak_limit))
    with torch.no_grad():
        for _ in range(30):d=constrain_delta(d,x,proj,20.-relax_db,peak_limit)
    return (x+d).detach().cpu().numpy()
