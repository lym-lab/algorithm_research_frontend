"""Sensitivity-guided spectral selection for a fixed, protected reference."""
import torch
from .staged_recovery import NativeFeatures
from .masking import MaskingProjection
from .recovery import constrain_delta


def sensitive_projection(model, crop, prior, theta, peak, attr, pp, fraction=.2):
    if not 0 < fraction <= 1:
        raise ValueError('Invalid retained fraction')
    device = next(model.parameters()).device
    x = torch.as_tensor(crop, device=device, dtype=torch.float32)
    y = torch.as_tensor(prior, device=device, dtype=torch.float32)
    features = NativeFeatures(pp, attr).to(device)
    cfg = {k: pp[k] for k in ('n_fft', 'hop_length', 'win_length')}
    cap = MaskingProjection(theta, peak, **cfg, margin_db=0.).to(device)
    def encode(wave):
        return model.speaker_encoder(features(wave))
    with torch.no_grad():
        direction = encode(y) - encode(x)
        spectrum = torch.stft(y-x, **cfg, window=cap.window, return_complex=True)
        scores = torch.zeros_like(spectrum.real)
    def inverse(s):
        return torch.istft(s, **cfg, window=cap.window, length=x.numel())
    for i in range(8):
        scale = torch.full_like(scores, (i+.5)/8, requires_grad=True)
        value = (encode(x+inverse(spectrum*scale))*direction).sum()
        scores.add_(torch.autograd.grad(value, scale)[0]/8)
    with torch.no_grad():
        indices = scores.flatten().topk(max(1, int(scores.numel()*fraction))).indices
        selected = torch.zeros_like(scores).flatten().scatter_(0, indices, 1.).reshape_as(scores)
        delta = inverse(selected*spectrum)
        # Re-impose the original masking and energy limits after resynthesis.
        for _ in range(30):
            delta = constrain_delta(delta, x, cap, 20., .1)
        return (x+delta).cpu().numpy()
