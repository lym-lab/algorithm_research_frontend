"""Paper-explicit FT/Haar/matrix/CSVD core, separated from unknown PC coupling.

Eq4/5 directional coordinates are implemented as their own function. The
paper does not specify how that estimate changes Eq6/7 filters, so this module
DOES NOT relabel ordinary Haar as completed PC-DWT. Haar applies to the original
windowed samples, not to an invented radius/phase signal. Eq20 gives LEFT
singular vectors; right vectors are derived dimensionally from U^T X / sigma.
Eq23 reconstructs X,not U^T X coordinates. This mathematical completion is explicit.
"""
from dataclasses import dataclass
import numpy as np
from .audio import frame_audio,analysis_window,haar_forward,haar_inverse,reconstruct
from .features import extract_features
from .pc_directional import forward as pc_forward,inverse as pc_inverse

@dataclass
class Frontend:
    coefficients:np.ndarray
    raw_coefficients:np.ndarray
    windowed_frames:np.ndarray
    frame_metadata:dict
    window:np.ndarray
    active_frames:np.ndarray
    thresholds:np.ndarray
    window_length:int
    hop_length:int
    sample_rate:int=16000
    threshold_scale:float=1.0
    pc_mode:str="none"
    decompose:bool=True
    def synthesize(self,coefficients=None):
        c=self.coefficients if coefficients is None else np.asarray(coefficients,dtype=np.float64)
        if c.shape!=self.coefficients.shape or not np.isfinite(c).all():raise ValueError('Coefficient shape/value mismatch')
        samples=haar_inverse(c[:,0],c[:,1]) if self.decompose else c.transpose(0,2,1).reshape(len(c),-1)
        if self.pc_mode=="squared_angle_signed_cartesian":samples=pc_inverse(samples)
        return reconstruct(samples,self.window,self.frame_metadata)
    def features(self):
        c=self.coefficients[self.active_frames]
        return extract_features(self.windowed_frames[self.active_frames],self.sample_rate,
          {'approximation':c[:,0],'detail':c[:,1]})

@dataclass
class CorrelationFactors:
    left:np.ndarray
    singular_values:np.ndarray
    right_t:np.ndarray
    correlation:np.ndarray
    rank:np.ndarray
    def matrix(self):return (self.left*self.singular_values[...,None,:])@self.right_t

def pc_direction_equations(c1,c2):
    """Literal Eq4/5. Pair selection/coupling is NOT guessed here.

    At(0,0),angle is undefined and valid=False. Squared-coordinate direction
    loses signs and is not an invertible audio transform.
    """
    first,second=np.broadcast_arrays(np.asarray(c1,dtype=float),np.asarray(c2,dtype=float))
    if not np.isfinite(first).all() or not np.isfinite(second).all():raise ValueError('Finite Cartesian values required')
    a,b=first**2,second**2;valid=(a+b)>0
    tangent=np.divide(b,a,out=np.full_like(a,np.inf),where=a>0)
    tangent=np.where(valid,tangent,np.nan)
    angle=np.where(valid,np.arctan2(b,a),np.nan)
    return {'radius_squared':a+b,'tan_angle':tangent,'angle':angle,'valid':valid}

def analyze(audio,window_length=1024,hop_length=512,hard_threshold=True,threshold_scale=1.0,pc_mode="none",
            *,window_mode="standard_flattop",decompose=True):
    if pc_mode not in ("none","squared_angle_signed_cartesian"):raise ValueError("Unknown PC connection")
    if not np.isfinite(threshold_scale) or threshold_scale<0:raise ValueError('Nonnegative finite threshold multiplier required')
    x=np.asarray(audio,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError('Finite mono waveform required')
    if not isinstance(window_length,int) or window_length%2:raise ValueError('Even window length required')
    f,metadata=frame_audio(x,window_length,hop_length);window=analysis_window(window_length,window_mode)
    windowed=f*window
    directional=pc_forward(windowed) if pc_mode=="squared_angle_signed_cartesian" else windowed
    a,d=haar_forward(directional) if decompose else (directional[:,::2],directional[:,1::2])
    raw=np.stack([a,d],axis=1);c=raw.copy();threshold=np.zeros(len(f))
    if hard_threshold:
        sigma=np.median(np.abs(d-np.median(d,axis=1,keepdims=True)),axis=1)/.67448975
        threshold=threshold_scale*sigma*np.sqrt(2*np.log(d.shape[-1]))
        c[:,1]=np.where(np.abs(d)<threshold[:,None],0,d)
    starts=np.arange(len(f))*hop_length-metadata['pad']
    active=np.flatnonzero((starts>=0)&(starts+window_length<=len(x)))
    if not len(active):raise ValueError('No complete frame in audio')
    return Frontend(c,raw,windowed,metadata,window,active,threshold,window_length,hop_length,
                    threshold_scale=float(threshold_scale),pc_mode=pc_mode,decompose=decompose)

def correlation_svd(matrices):
    x=np.asarray(matrices,dtype=np.float64)
    if x.ndim<2 or not all(x.shape) or not np.isfinite(x).all():raise ValueError('Finite nonempty matrices required')
    n=x.shape[-1];c=x@np.swapaxes(x,-1,-2)/n
    e,u=np.linalg.eigh(c);e=e[...,::-1];u=u[...,::-1]
    # Unit-column norm from eigh is the Eq22 per-eigenvector reading.
    largest=np.argmax(np.abs(u),axis=-2)
    signs=np.take_along_axis(u,largest[...,None,:],axis=-2).squeeze(-2)
    u*=np.where(signs<0,-1.,1.)[...,None,:]
    bound=np.finfo(float).eps*max(x.shape[-2:])*np.maximum(np.max(np.abs(e),axis=-1,keepdims=True),np.finfo(float).tiny)
    if np.any(e < -10*bound):raise ArithmeticError('Correlation matrix not positive semidefinite')
    keep=e>bound;s=np.sqrt(np.maximum(e,0)*n)
    s=np.where(keep,s,0.)
    numerator=np.swapaxes(u,-1,-2)@x
    right=np.divide(numerator,s[..., :,None],out=np.zeros_like(numerator),where=s[..., :,None]>0)
    return CorrelationFactors(u,s,right,c,np.sum(keep,axis=-1))

def coefficient_blocks(frontend):
    """Consecutive real coefficient frames,not two-value image padding.

    The128x128 tiling is an explicit layout completion because the paper does
    not define it. Last incomplete block has a coefficient mask; no data drops.
    """
    x=correlation_svd(frontend.coefficients[frontend.active_frames]).matrix()
    width=x.shape[1]*x.shape[2]
    if 128*128%width:raise ValueError('Cannot tile coefficients exactly without resizing')
    frames_per_block=128*128//width;count=(len(x)+frames_per_block-1)//frames_per_block
    blocks=np.zeros((count*frames_per_block,width),dtype=np.float32)
    valid=np.zeros_like(blocks,dtype=np.uint8)
    blocks[:len(x)]=x.reshape(len(x),width);valid[:len(x)]=1
    return blocks.reshape(count,1,128,128),valid.reshape(count,1,128,128),{
      'frames_per_block':frames_per_block,'valid_frames':len(x),'coefficient_width_per_frame':width,
      'input_layout':'consecutive2-bandHaarcoefficients,no interpolation;project completion',
      'csvd_matrix':'Eq23three-factor reconstruction,not rotated coordinates',
      'pc_status':frontend.pc_mode,
      'pc_completion_scope':'squared-angle sign-preserving Cartesian reparameterization is a project completion,not author code'}
