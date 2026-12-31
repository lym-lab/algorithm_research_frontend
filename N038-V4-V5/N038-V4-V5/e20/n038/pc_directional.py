"""Explicit invertible completion connecting paper Eq4/5 PC direction to Haar.

For adjacent real samples a,b, Eq4 gives r²=a²+b² and Eq5 gives
angle=atan2(b²,a²). Represent that polar point in Cartesian form while retaining
original coordinate signs. This preserves the paper's squared-angle ratio and
radius and is invertible without original-waveform side information.

Adjacent pairing and sign retention are necessary PROJECT COMPLETIONS; the
paper does not specify them. This is not advertised as recovered author code.
"""
import numpy as np

def forward(samples):
    x=np.asarray(samples,dtype=np.float64)
    if x.ndim<1 or x.shape[-1]%2 or not np.isfinite(x).all():raise ValueError('Finite even-width samples required')
    a=x[...,::2];b=x[...,1::2]
    r=np.hypot(a,b);safe=np.maximum(r,np.finfo(float).tiny)
    # Normalize before squaring to avoid overflow/underflow ofa²/b².
    u=(a/safe)**2;v=(b/safe)**2;den=np.hypot(u,v)
    one=np.divide(u,den,out=np.zeros_like(u),where=den>0)
    two=np.divide(v,den,out=np.zeros_like(v),where=den>0)
    out=np.empty_like(x)
    out[...,::2]=np.copysign(r*one,a)
    out[...,1::2]=np.copysign(r*two,b)
    return out

def inverse(samples):
    y=np.asarray(samples,dtype=np.float64)
    if y.ndim<1 or y.shape[-1]%2 or not np.isfinite(y).all():raise ValueError('Finite even-width samples required')
    p=y[...,::2];q=y[...,1::2];r=np.hypot(p,q)
    safe=np.maximum(np.maximum(np.abs(p),np.abs(q)),np.finfo(float).tiny)
    one=np.abs(p)/safe;two=np.abs(q)/safe;den=one+two
    fraction=np.divide(one,den,out=np.zeros_like(one),where=den>0)
    out=np.empty_like(y)
    out[...,::2]=np.copysign(r*np.sqrt(fraction),p)
    out[...,1::2]=np.copysign(r*np.sqrt(np.maximum(1-fraction,0)),q)
    # Use direct symmetric fraction for tinyq to avoid cancellation of1-fraction.
    second=np.divide(two,den,out=np.zeros_like(two),where=den>0)
    out[...,1::2]=np.copysign(r*np.sqrt(second),q)
    return out
