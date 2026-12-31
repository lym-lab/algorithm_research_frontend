"""Explicit seven-family candidate decoder connected to the GFEVO API.

Paper lacks feature-to10D/location map. The completion below uses eight numeric
features (two subband peaks),a time preference,and one coefficient-site offset.
All seven named families have numerical terms,not merely an energy gate.
GFEVO Eq14/15 updates remain declared interpretations in optimization.py.
"""
from dataclasses import dataclass
import numpy as np
from .optimization import search

@dataclass
class Location:
    first_active_index:int
    frame_indices:np.ndarray
    sites:np.ndarray
    feature_distance:float
    feature_values:np.ndarray

class FeatureLocationSpace:
    def __init__(self,frontend,payload_bits,bits_per_frame=32,min_gain=.15):
        if not isinstance(payload_bits,int) or payload_bits<1 or bits_per_frame<1:raise ValueError('Positive payload capacity required')
        self.frontend=frontend;self.bits_per_frame=bits_per_frame
        self.required_frames=(payload_bits+bits_per_frame-1)//bits_per_frame
        features=frontend.features();self.names=features.names
        if len(self.names)!=8:raise ValueError('Expected seven families with two subband peaks')
        if self.required_frames>len(features.values):raise ValueError('Payload exceeds complete-frame capacity')
        values=features.values
        prefix=np.vstack([np.zeros((1,values.shape[1])),np.cumsum(values,axis=0)])
        self.values=(prefix[self.required_frames:]-prefix[:-self.required_frames])/self.required_frames
        self.minimum=self.values.min(axis=0);span=np.ptp(self.values,axis=0)
        self.span=np.where(span>1e-12,span,1.)
        self.normalized=(self.values-self.minimum)/self.span
        self.time=np.linspace(0,1,len(self.values)) if len(self.values)>1 else np.zeros(1)
        w=frontend.window.reshape(-1,2)
        self.valid_columns=np.flatnonzero(np.min(np.abs(w),axis=1)>=min_gain)
        # Requiring consecutive columns makes selected sample pairs disjoint
        # across half-overlap frames for the separate Haar-QIM integration control.
        self.site_starts=[int(k) for k in self.valid_columns if all(k+j in self.valid_columns for j in range(bits_per_frame))]
        if not self.site_starts:raise ValueError('Not enough conditioned adjacent coefficient slots')
        self.definition='feature_nearest_region_v1:8feature distances+time preference;last variable sets site offset'
    def decode(self,position):
        p=np.asarray(position,dtype=np.float64)
        if p.shape!=(10,) or not np.isfinite(p).all() or np.any(np.abs(p)>10+1e-9):raise ValueError('Expected10bounded variables')
        target=(np.clip(p,-10,10)+10)/20
        distance=np.sum((self.normalized-target[:8])**2,axis=1)+(self.time-target[8])**2
        index=int(np.argmin(distance))
        offset=min(int(target[9]*len(self.site_starts)),len(self.site_starts)-1)
        first=self.site_starts[offset]
        return Location(index,self.frontend.active_frames[index:index+self.required_frames].copy(),
          np.arange(first,first+self.bits_per_frame),float(distance[index]),self.values[index].copy())

def optimize_location(space,evaluate_ber,*,fitness_scope,receiver_kind,population=20,max_evaluations=350,seed=0):
    if not isinstance(fitness_scope,str) or not fitness_scope.strip():raise ValueError('An explicit receiver/metric scope is required')
    if receiver_kind not in ('neural','public_coefficient_control','reference_side_information'):raise ValueError('Explicit receiver kind required')
    trace=[]
    def objective(position):
        location=space.decode(position);value=float(evaluate_ber(location))
        if not np.isfinite(value) or not 0<=value<=1:raise ValueError('Receiver must return BER in[0,1]')
        trace.append({'evaluation':len(trace)+1,'first_active_index':location.first_active_index,
          'first_site':int(location.sites[0]),'ber':value})
        return value
    result=search(objective,population=population,max_evaluations=max_evaluations,seed=seed,method='gfevo')
    return result,space.decode(result.position),{'fitness_scope':fitness_scope,'trace':trace,
      'feature_names':space.names,'feature_count':8,'families':7,'decoder_definition':space.definition,
      'decoder_is_author_defined':False,'receiver_kind':receiver_kind,'objective_is_neural_ber':receiver_kind=='neural',
      'evaluations':result.evaluations,'population':population}
