"""GFEVO interpretation with strict objective-call budget; project choices are explicit."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SearchResult:
    position: np.ndarray
    fitness: float
    evaluations: int
    best_history: tuple
    seed: int
    method: str

def search(objective, dimensions=10, lower=-10., upper=10., population=20,
           max_evaluations=350, seed=0, method="gfevo", scale=1.0, stability_bound=0.5):
    if dimensions<1 or population<2 or max_evaluations<population or lower>=upper:
        raise ValueError("Invalid search bounds or budget")
    if method not in ("gfevo","evo","pso","aco","coa","random"):
        raise ValueError("Unknown optimizer")
    rng=np.random.default_rng(seed);span=upper-lower
    if method=="gfevo":
        # Exactly the exponential expression of paper Eq10, not a Gamma RNG.
        x=lower+span*(1-np.exp(-rng.random((population,dimensions))*scale*population/dimensions))
    else:x=rng.uniform(lower,upper,(population,dimensions))
    scores=np.empty(population);history=[];calls=0
    best_score=float("inf");best=x[0].copy()
    def evaluate(p):
        nonlocal calls,best_score,best
        v=float(objective(p.copy()))
        if not np.isfinite(v):raise ValueError("Objective returned nonfinite value")
        calls+=1
        if v<best_score:best_score=v;best=p.copy()
        history.append(best_score)
        return v
    for i in range(population):scores[i]=evaluate(x[i])
    velocity=np.zeros_like(x);personal=x.copy();personal_scores=scores.copy()
    while calls<max_evaluations:
        center=np.mean(x,axis=0);worst=float(np.max(scores));minimum=float(np.min(scores))
        for i in range(population):
            if calls>=max_evaluations:break
            distances=np.linalg.norm(x-x[i],axis=1);distances[i]=np.inf
            neighbor=x[np.argmin(distances)]
            stability=(scores[i]-minimum)/(worst-minimum) if worst>minimum else 0.5
            if method in ("gfevo","evo"):
                r=rng.random(4)
                if stability>stability_bound:
                    # Eq14/15 are undefined compositions. Explicit choice:
                    # convex movement towards best/nearest plus 5% bounded exploration.
                    target=best if rng.random()<0.5 else neighbor
                    candidates=[x[i]+r[0]*(target-x[i])+0.05*span*rng.normal(size=dimensions)]
                else:
                    candidates=[x[i]+(r[0]*best-r[1]*center)/max(stability,0.1),
                                x[i]+r[2]*best-r[3]*neighbor]
            elif method=="pso":
                velocity[i]=0.729*velocity[i]+1.494*rng.random(dimensions)*(personal[i]-x[i])+1.494*rng.random(dimensions)*(best-x[i])
                candidates=[x[i]+velocity[i]]
            elif method=="aco":
                # Continuous archive Gaussian sampling (ACO_R-style interpretation).
                order=np.argsort(scores);rank=np.arange(population);weights=np.exp(-rank**2/(2*(0.3*population)**2));weights/=weights.sum()
                selected=x[order[rng.choice(population,p=weights)]]
                deviation=np.maximum(np.mean(np.abs(x-selected),axis=0)*0.85,span*1e-4)
                candidates=[selected+rng.normal(size=dimensions)*deviation]
            elif method=="coa":
                # One-pack social condition update; replacement is greedy.
                idx=rng.choice(population,2,replace=False)
                candidates=[x[i]+rng.random()*(best-x[idx[0]])+rng.random()*(np.median(x,axis=0)-x[idx[1]])]
            else:candidates=[rng.uniform(lower,upper,dimensions)]
            for candidate in candidates:
                if calls>=max_evaluations:break
                candidate=np.clip(candidate,lower,upper)
                value=evaluate(candidate)
                if method=="pso" or value<scores[i]:
                    x[i]=candidate;scores[i]=value
                if value<personal_scores[i]:personal[i]=candidate;personal_scores[i]=value
    return SearchResult(best,best_score,calls,tuple(history),seed,method)

def select_positions(position,coefficient_count,payload_bits):
    """10 continuous variables -> unique coefficient slots (project choice).

    Dimension0 sets traversal offset; remaining9 define positive cyclic strides.
    No duplicate sites, no invalid indices, no payload labels in site selection.
    """
    p=np.asarray(position,dtype=float)
    if p.shape!=(10,) or not np.isfinite(p).all() or not 0<payload_bits<=coefficient_count:
        raise ValueError("Invalid location request")
    offset=int(np.floor((np.clip(p[0],-10,10)+10)/20*(coefficient_count-1)))
    strides=1+np.floor((np.clip(p[1:],-10,10)+10)/20*max(1,coefficient_count//8)).astype(int)
    slots=[];seen=set();cursor=offset;k=0
    while len(slots)<payload_bits and k<coefficient_count*4:
        if cursor not in seen:slots.append(cursor);seen.add(cursor)
        cursor=(cursor+strides[k%9])%coefficient_count;k+=1
    for cursor in range(coefficient_count):
        if len(slots)==payload_bits:break
        slot=(cursor+offset)%coefficient_count
        if slot not in seen:slots.append(slot);seen.add(slot)
    return np.asarray(slots,dtype=np.int64)

