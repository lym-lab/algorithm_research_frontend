"""Table 1 / section 3.2.4 SC-SGELU-DCNN interpretation. Array layout NHWC.
Dense128 and final maps use tied block-sparse weights, 4 hidden neurons per site.
The paper does not prescribe these masks, the grid layout, eta, or the update rule.
"""
import numpy as np
from scipy.special import erf,expit

def pack(c,frames,sites):
    """Only received coefficients and public locations. 32 tiles, 16 x 32 each."""
    frames=np.asarray(frames,dtype=int)
    sites=np.asarray(sites,dtype=int)
    if c.ndim!=3 or c.shape[1]!=2 or sites.shape!=(len(frames),32):
        raise ValueError('Invalid 32 bit/frame input')
    if np.any(sites<0) or np.any(sites+1>=c.shape[2]):raise ValueError('Invalid pair')
    # Context = 8 frames x 2 bands x 32 columns around each public location.
    context=abs(c)/np.maximum(np.sqrt(np.mean(c*c,axis=(1,2),keepdims=True)),4/32768)
    fi=np.clip(frames[:,None,None,None,None]+np.arange(-4,4)[None,None,:,None,None],0,len(c)-1)
    col=np.clip(sites[:,:,None,None,None]+np.arange(-16,16),0,c.shape[-1]-1)
    patches=context[fi,np.arange(2)[None,None,None,:,None],col].reshape(len(frames),32,16,32)
    ordered=patches[:,:,8,16:18].copy()
    ordered/=np.maximum(np.linalg.norm(ordered,axis=2,keepdims=True),1e-8)
    # A fixed magnification in the query tile keeps the left/right ordering
    # through both pool stages. No difference sign, reference or label as input.
    patches=np.minimum(patches,4).astype('f')*.04
    patches[:,:,2:14,2:14]=ordered[:,:,0,None,None]
    patches[:,:,2:14,18:30]=ordered[:,:,1,None,None]
    return patches.reshape(-1,8,4,16,32).transpose(0,1,3,2,4).reshape(-1,128,128,1)

def init(seed):
    r=np.random.default_rng(seed)
    def wt(shape,n):return (r.standard_normal(shape)*np.sqrt(2/n)).astype('f')
    def bias(n):return np.zeros(n,'f')
    return [wt((9,32),9),bias(32),wt((3,3,32),9),bias(32),
            wt((32,64),32),bias(64),wt((4*64,2),4*64),bias(2),np.zeros((2,1),dtype="f")]

def sgelu(a):
    return (.5*a)*(1+erf(a*np.float32(2**-.5)))

def forward(images,p):
    """Single-pass classifier. Signed logits, no analytic readout."""
    if images.shape[1:]!=(128,128,1):raise ValueError('Expected 128x128x1')
    n=len(images)
    k,b,d,db,pw,pb,fc,fb,out=p
    z=np.pad(images[...,0],((0,0),(1,1),(1,1)))
    z=np.lib.stride_tricks.sliding_window_view(z,(3,3),axis=(1,2)).reshape(-1,9)
    z=np.abs(sgelu(z@k+b)).reshape(n,64,2,64,2,32).max(axis=(2,4))
    padded=np.pad(z,((0,0),(1,1),(1,1),(0,0)))
    dw=np.broadcast_to(db,z.shape).copy()
    for i in range(3):
        for j in range(3):
            dw+=padded[:,i:i+64,j:j+64]*d[i,j]
    z=np.abs(sgelu(dw@pw+pb)).reshape(n,32,2,32,2,64).mean(axis=(2,4))
    # Flatten a fixed subset of the 64x32x32 pooled map per tile.
    tiles=z.reshape(n,8,4,4,8,64).transpose(0,1,3,2,4,5)
    selected=np.take(tiles[:,:,:,1:3],[1,2,5,6],axis=4).reshape(n,32,-1)
    # Shared weights over the two halves, two activations per side.
    # Equal and opposite output blocks enforce odd symmetry. Orientation
    # is learned from labels, with the final layer initialized to zero.
    selected=selected.reshape(n,32,2,2,2,64).transpose(0,1,3,2,4,5).reshape(n,32,2,256)
    hidden=sgelu(selected@fc+fb)
    return ((hidden[:,:,0]-hidden[:,:,1])@out).reshape(n,32)

def predict(x,p):
    return np.vstack([expit(forward(x[i:i+4],p)) for i in range(0,len(x),4)])

def masked_mse(a,b):
    valid=b>=0
    return float(np.mean((a[valid]-b[valid])**2)) if not valid.all() else float(np.mean((a-b)**2))

def update_batch(p, inputs, labels, rng, predict_probabilities):
    loss=masked_mse(predict_probabilities(inputs,p),labels)
    direction=[rng.choice(np.array([-1.,1.],dtype='f'),size=w.shape) for w in p]
    origin=p
    for step in (-.001,.001):
        proposal=[w+step*g for w,g in zip(origin,direction)]
        score=masked_mse(predict_probabilities(inputs,proposal),labels)
        if score<loss:
            loss,p=score,proposal
    return p

def optimize(x,y,xv,yv,seed,epochs,save_epoch,epoch_callback=None,*,resume=None,
             predict_probabilities=predict,early_stop=True):
    """Project completion of unspecified candidate search. Every layer participates.
    Batch 32, MSE (=Eq37 sum divided by constant count), early stop 10.
    """
    if not 10<=epochs<=100:raise ValueError('Expected 10 to 100 epochs')
    rng=np.random.default_rng(seed+1057)
    p=init(seed)
    best=np.inf
    saved=None
    patience=0
    history=[]
    if resume is not None:
        p, saved, patience, history, rng_state = resume
        rng.bit_generator.state = rng_state
        best = min(record['validation_mse'] for record in history)
    for epoch in range(len(history),epochs):
        if early_stop and epoch>=10 and patience>=10:break
        order=rng.permutation(len(y))
        for start in range(0,len(y),32):
            idx=order[start:start+32]
            p=update_batch(p,x[idx],y[idx],rng,predict_probabilities)
        prob=predict_probabilities(xv,p)
        score=masked_mse(prob,yv)
        if not np.isfinite(score):raise ArithmeticError('Non-finite loss')
        valid=yv>=0
        record={'epoch':epoch+1,'validation_mse':score,'validation_ber':float(np.mean((prob[valid]>=.5)!=yv[valid]))}
        history.append(record)
        if score<best:
            best,saved,patience=score,[w.copy() for w in p],0
            save_epoch(saved,record)
        else:patience+=1
        if epoch_callback is not None:epoch_callback(p,saved,patience,history,rng.bit_generator.state)
        print('epoch',epoch+1,'validation',record,flush=True)
    return saved,history
