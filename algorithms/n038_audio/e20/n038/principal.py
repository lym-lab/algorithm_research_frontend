"""Actual relational coefficient embedding candidate,not author-disclosed rule.

Paper explicitly takes important+adjacent coefficients as neural input but
omits how bits modify them. Here magnitude ordering with a positive margin is
an explicit gap completion. Pair locations use source-only coefficient similarity,
not payload labels. Projected waveform updates use forwardPC/Haar/CSVD coordinates
and inverseCSVD/Haar/PC. Public reader uses no original basis/phase/host.
"""
import numpy as np
from .paper_frontend import analyze,correlation_svd

# Experimental variant: operate on singular coordinates, invert before synthesis.
# The receiver recovers its own basis. No reference basis is transmitted.
def coordinates(c):
    return correlation_svd(c).left.swapaxes(1,2) @ c

from .payload import checked_bits

PC_MODE='squared_angle_signed_cartesian'

def choose_pairs(frontend,frame_indices,bits_per_frame=32,preferred_column=None,
                 *,min_gain=.15,use_csvd=True):
    frames=np.asarray(frame_indices,dtype=int)
    gains=np.min(np.abs(frontend.window.reshape(-1,2)),axis=1)
    eligible=np.flatnonzero(gains>=min_gain)
    candidates=eligible[np.isin(eligible+1,eligible)]
    output=[]
    matrix=coordinates(frontend.coefficients) if use_csvd else frontend.coefficients
    for f in frames:
        c=np.abs(matrix[f,0]);scale=max(float(np.sqrt(np.mean(c[eligible]**2))),1e-8)
        difference=np.abs(c[candidates]-c[candidates+1])/scale
        if preferred_column is not None:difference=difference+.25*np.abs(candidates-float(preferred_column))/len(gains)
        order=np.argsort(difference,kind='stable');used=set();selected=[]
        for index in order:
            column=int(candidates[index])
            if column in used or column+1 in used:continue
            selected.append(column);used.update((column,column+1))
            if len(selected)==bits_per_frame:break
        if len(selected)!=bits_per_frame:
            # Greedy similarity order can fragment an otherwise usable run.
            disjoint=[]
            for column in candidates:
                if not disjoint or column>disjoint[-1]+1: disjoint.append(int(column))
            if len(disjoint)<bits_per_frame:raise ValueError('Insufficient disjoint adjacent pairs')
            scores=dict(zip(candidates,difference))
            selected=sorted(disjoint,key=scores.__getitem__)[:bits_per_frame]
        output.append(selected)
    return np.asarray(output,dtype=int)

def embed(audio,frame_indices,bits,*,window_length=1024,hop_length=512,threshold_scale=.125,
          pc_mode=PC_MODE,relative_margin=.08,max_iterations=40,preferred_column=None,
          bits_per_frame=32,window_mode="standard_flattop",min_gain=.15,decompose=True,use_csvd=True):
    x=np.asarray(audio,dtype=np.float64);payload=checked_bits(bits);frames=np.asarray(frame_indices,dtype=int)
    if not len(payload) or len(payload)!=len(frames)*bits_per_frame:raise ValueError('Payload/frame mismatch')
    if not np.isfinite(relative_margin) or relative_margin<=0:raise ValueError('Positive relative margin required')
    def analysis(signal,threshold):
        return analyze(signal,window_length,hop_length,threshold,threshold_scale,pc_mode,
                       window_mode=window_mode,decompose=decompose)
    def matrix(frontend):
        c=frontend.coefficients
        return coordinates(c) if use_csvd else c.copy()
    frontend=analysis(x,decompose)
    if not np.all(np.isin(frames,frontend.active_frames)):raise ValueError('Selected frames outside complete signal')
    sites=choose_pairs(frontend,frames,bits_per_frame,preferred_column,min_gain=min_gain,use_csvd=use_csvd)
    original=frontend.synthesize()
    marked=original.copy();labels=payload.reshape(len(frames),bits_per_frame)
    desired=2*labels.astype(float)-1
    initial=np.abs(matrix(frontend)[frames,0,:])
    scale=np.sqrt(np.mean(initial**2,axis=1))
    # Keep an explicit PCM resolution floor;source-normalized margin is frozen
    # only for embedding. Receiver needs sign relation,not this clean scale.
    margins=np.maximum(relative_margin*scale,4/32768)[:,None]
    used=0
    for iteration in range(max_iterations):
        current=analysis(marked,False)
        basis=correlation_svd(current.coefficients).left
        coefficients=basis.swapaxes(1,2) @ current.coefficients
        selected=coefficients[frames,0,:]
        first=np.take_along_axis(selected,sites,axis=1)
        second=np.take_along_axis(selected,sites+1,axis=1)
        a=np.abs(first);b=np.abs(second);difference=a-b
        if np.all(desired*difference>=margins*.9):break
        target_difference=np.where(desired*difference>=margins,difference,desired*margins)
        midpoint=np.maximum((a+b)/2,np.abs(target_difference)/2)
        new_a=midpoint+target_difference/2;new_b=midpoint-target_difference/2
        for row,frame in enumerate(frames):
            coefficients[frame,0,sites[row]]=np.copysign(new_a[row],first[row])
            coefficients[frame,0,sites[row]+1]=np.copysign(new_b[row],second[row])
        # Inverse ofEq23 reconstructs coefficient matrix;then inverseHaar/PC/WOLA.
        proposal=current.synthesize(basis @ coefficients)
        if not np.isfinite(proposal).all():raise ArithmeticError('Invalid inverse transform')
        marked=proposal;used=iteration+1
    public={'domain':'principal_coordinates_v1','window_length':window_length,'hop_length':hop_length,'threshold_scale':threshold_scale,
      'pc_mode':pc_mode,'frame_indices':frames.tolist(),'sites':sites.tolist(),'valid_bits':len(payload),
      'window_mode':window_mode,'decompose':decompose,'use_csvd':use_csvd,
      'original_samples':len(x),'embedding_rule':'adjacent_magnitude_margin_v1_PROJECT_COMPLETION',
      'relative_margin':relative_margin,'iterations_used':used,'preferred_column':preferred_column,
      'side_information':'public frame/pair locations only;no original coefficient,basis,phase or labels'}
    return marked,public

def received_values(audio,public):
    x=np.asarray(audio,dtype=np.float64)
    if x.ndim!=1 or len(x)!=public['original_samples']:raise ValueError('Synchronized waveform required')
    prohibited={'basis','original_coefficients','original_audio','labels','payload'}
    if prohibited.intersection(public):raise ValueError('Private side information forbidden')
    decomposition=public.get('decompose',True)
    frontend=analyze(x,public['window_length'],public['hop_length'],decomposition,
      public['threshold_scale'],public['pc_mode'],window_mode=public.get('window_mode','standard_flattop'),
      decompose=decomposition)
    c=coordinates(frontend.coefficients) if public.get('use_csvd',True) else frontend.coefficients
    frames=np.asarray(public['frame_indices']);sites=np.asarray(public['sites'])
    values=c[frames,0,:]
    a=np.take_along_axis(values,sites,axis=1)
    b=np.take_along_axis(values,sites+1,axis=1)
    return a,b,frontend

def extract(audio,public):
    a,b,_=received_values(audio,public)
    return (np.abs(a)>=np.abs(b)).astype(np.uint8).reshape(-1)[:public['valid_bits']]
