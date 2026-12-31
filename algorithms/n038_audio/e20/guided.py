"""Project extension: energy-guided initialization and a discrete location scan.
All injected proposals are charged to the same call budget. No payload or
measurement is inspected by the initializer. This is not the author's GFEVO.
"""
from types import SimpleNamespace
import numpy as np
def guided(objective,sp,scale,bound,seed,rounds=False):
    n=40;dim=10;span=20.;lo=-10.;hi=10.
    rng=np.random.default_rng(seed);scan=np.random.default_rng(50000+seed)
    x=lo+span*(1-np.exp(-rng.random((n,dim))*scale*n/dim))
    f=sp.frontend
    power=np.mean(f.coefficients[f.active_frames,0,:]**2,axis=1)
    e=np.convolve(power,np.ones(sp.required_frames),mode='valid')
    rank=np.argsort(e,kind='stable')
    cols=len(sp.site_starts)
    def point(j,k):
        return np.clip(lo+span*np.r_[sp.normalized[j],sp.time[j],(k+.5)/cols],lo,hi)
    start=20
    for j,count in zip(rank,[10,6,3,1]):
        for t in range(count):
            x[start]=point(j,int((t+.5)*cols/count));start+=1
    seen=set();orders={};history=[];end=[];best_score=float('inf');best=None;best_frame=None
    def evaluate(p):
        nonlocal best_score,best,best_frame
        loc=sp.decode(p);j=loc.first_active_index;k=sp.site_starts.index(int(loc.sites[0]))
        seen.add((j,k))
        value=float(objective(p))
        if value<best_score:
            best_score=value;best=p.copy();best_frame=j
        history.append(best_score)
        return value
    scores=np.array([evaluate(p) for p in x])
    end.append(len(history))
    def propose(p):
        if (len(history)-n)%2==0:
            j=best_frame
            if j not in orders:orders[j]=list(scan.permutation(cols))
            while orders[j]:
                k=orders[j].pop()
                if (j,k) not in seen:return point(j,k)
        return np.clip(p,lo,hi)
    def result():
        return SimpleNamespace(fitness=best_score,position=best,evaluations=len(history),best_history=history,end_calls=end)
    for gen in range(50):
        center=x.mean(axis=0);worst=float(scores.max());minimum=float(scores.min())
        for i in range(n):
            distances=np.linalg.norm(x-x[i],axis=1);distances[i]=np.inf
            neighbor=x[np.argmin(distances)]
            stability=(scores[i]-minimum)/(worst-minimum) if worst>minimum else .5
            r=rng.random(4)
            if stability>bound:
                target=best if rng.random()<.5 else neighbor
                candidates=[x[i]+r[0]*(target-x[i])+.05*span*rng.normal(size=dim)]
            else:
                candidates=[x[i]+(r[0]*best-r[1]*center)/max(stability,.1),x[i]+r[2]*best-r[3]*neighbor]
            for proposal in candidates:
                if not rounds and len(history)==350:return result()
                candidate=propose(proposal);value=evaluate(candidate)
                if value<scores[i]:x[i]=candidate;scores[i]=value
        end.append(len(history))
    return result()
