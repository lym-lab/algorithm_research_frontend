"""N038 A. Optional CPU kernels; no access to labels during prediction.
NumPy path is for the same selected spatial outputs as network.forward.
The strict update path uses the supplied backend and original microbatch size.
"""
import numpy as np
from scipy.special import expit
from network import sgelu, masked_mse

def selected_forward(images,p):
    if images.shape[1:]!=(128,128,1) or images.dtype!=np.float32:
        raise ValueError("Expected float32 NHWC from network.pack")
    k,b,d,db,pw,pb,fc,fb,out=p
    # Each selected 2x2 group in a half-tile needs only the interior 14x14.
    tiles=images[...,0].reshape(-1,8,16,8,16).transpose(0,1,3,2,4)
    halves=tiles.reshape(-1,14+2,14+2)[:,1:15,1:15]
    # Merge the 100 equal interior 3x3 windows only if their 12x12
    # source region is constant, as in network.pack. Keep every edge.
    z=np.lib.stride_tricks.sliding_window_view(halves,(3,3),axis=(1,2))
    center=halves[:,1:-1,1:-1]
    if np.all(center==center[:,:1,:1]):
        # 44 perimeter outputs and one common interior value.
        win=np.concatenate((z[:,0],z[:,-1],z[:,1:-1,0],z[:,1:-1,-1],z[:,1,1,None]),axis=1)
        v=np.abs(sgelu(win.reshape(-1,9)@k+b)).reshape(-1,45,32)
        core=v[:,44:45]
        pooled=np.broadcast_to(core[:,None],(len(v),6,6,32)).copy()
        for side,off in ((0,0),(-1,12)):
            pooled[:,side]=np.maximum(core,np.maximum(v[:,off:off+12:2],v[:,off+1:off+12:2]))
        for side,off in ((0,24),(-1,34)):
            pooled[:,1:-1,side]=np.maximum(core,np.maximum(v[:,off+1:off+9:2],v[:,off+2:off+9:2]))
            pooled[:,0,side]=np.maximum(pooled[:,0,side],v[:,off])
            pooled[:,-1,side]=np.maximum(pooled[:,-1,side],v[:,off+9])
    else:
        pooled=np.abs(sgelu(z.reshape(-1,9)@k+b)).reshape(-1,6,2,6,2,32).max(axis=(2,4))
    dw=np.broadcast_to(db,(len(halves),4,4,32)).copy()
    for i in range(3):
        for j in range(3):
            dw+=pooled[:,i:i+4,j:j+4]*d[i,j]
    x=np.abs(sgelu(dw.reshape(-1,32)@pw+pb)).reshape(-1,2,2,2,2,64).mean(axis=(2,4))
    hidden=sgelu(x.reshape(len(images),32,2,256)@fc+fb)
    return ((hidden[:,:,0]-hidden[:,:,1])@out).reshape(len(images),32)

def predict(x,p):
    return np.vstack([expit(selected_forward(x[i:i+4],p)) for i in range(0,len(x),4)])

def bounded_update(p, inputs, labels, rng, predict_probabilities, *, stats=None):
    """Same random stream and strict '<' test as network.update_batch.
    Only for deterministic, example-independent predictors split on blocks of 4.
    Never use for dropout, batch-normalised or stateful calls. No new tolerance.
    """
    current=predict_probabilities(inputs,p)
    loss=masked_mse(current,labels)
    if not np.isfinite(loss):raise FloatingPointError('Nonfinite current loss')
    direction=[rng.choice(np.array([-1.,1.],dtype='f'),size=w.shape) for w in p]
    origin=p
    # Remaining errors have nonnegative squares. Keep the exact same full
    # shape and reduction order, filling unknowns with zero error.
    for step in (-.001,.001):
        if loss==0.0: break
        proposal=[w+step*g for w,g in zip(origin,direction)]
        pred=np.empty_like(current)
        pred[:]=labels
        for i in range(0,len(labels),4):
            part=slice(i,i+4)
            pred[part]=predict_probabilities(inputs[part],proposal)
            if stats is not None:stats['candidate_blocks']+=len(pred[part])
            lower=masked_mse(pred,labels)
            if not np.isfinite(lower):raise FloatingPointError('Nonfinite proposal loss')
            if lower>=loss:break
        else:
            loss,p=lower,proposal
    return p
