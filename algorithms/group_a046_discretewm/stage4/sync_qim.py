"""Blind fixed-hop and packet phase search for the unchanged legacy DCT-QIM packet."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.fft import dct

from watermark.baseline import BANDS, FRAME_SIZE, MARKER, MIN_VOTE, _carrier, _decode, _packet, _validate_strength

MARK_SIGNS = np.asarray([1 if b=="0" else -1 for b in MARKER])


@dataclass(frozen=True)
class Evidence:
    phase: int
    rotation: int
    marker: float
    average: float
    smallest: float
    covered: bool
    match: bool
    crc: bool
    raw: str
    decoded: str

    @property
    def score(self):
        return self.marker + .8*self.average

    def accepted(self, threshold):
        return (self.covered and self.match and self.crc and self.smallest >= MIN_VOTE
                and self.average >= threshold)

    def report(self, valid):
        return {"candidate_bits": self.raw, "decoded_bits": self.decoded,
                "verified_watermark": self.raw if valid else None,
                "valid": valid, "marker_match": self.match, "checksum_match": self.crc,
                "phase_samples":self.phase,"packet_rotation":self.rotation,
                "mean_vote_agreement":self.average,"minimum_vote_agreement":self.smallest}


def empty_result(width):
    return {"candidate_bits":"","decoded_bits":"?"*width,"verified_watermark":None,"valid":False,
            "marker_match":False,"checksum_match":False}


def phase_evidence(samples, phase, width, strength, accepted_only_threshold=None):
    size = len(MARKER)+width+8
    count=(len(samples)-phase)//FRAME_SIZE
    if count*2<size:
        return []
    coeff = dct(samples[phase:phase+count*FRAME_SIZE].reshape(count,FRAME_SIZE),axis=1,norm="ortho")
    totals = np.zeros(size)
    den = np.zeros(size)
    for band, (even,odd) in enumerate(BANDS):
        _,_,x,y,ratio,good=_carrier(coeff,even,odd)
        positions=(2*np.flatnonzero(good)+band)%size
        weight=np.sqrt(np.minimum(x[good],y[good]))
        totals+=np.bincount(positions,weights=weight*np.cos(np.pi*ratio[good]/strength),minlength=size)
        den+=np.bincount(positions,weights=weight,minlength=size)
    norm=totals/np.maximum(den,1e-20)
    average=float(np.abs(norm).mean())
    smallest=float(np.abs(norm).min())
    covered=bool(np.all(den>0))
    if accepted_only_threshold is not None and (
            not covered or smallest < MIN_VOTE or average < accepted_only_threshold):
        return []
    # A frame contains the same two carrier bands; its slot rotation is always even.
    reports=[]
    for rotation in range(0,size,2):
        ordered=np.roll(norm,-rotation)
        binary="".join("1" if item<0 else "0" for item in ordered)
        mid=binary[len(MARKER):-8]
        decoded="".join(b if abs(v)>=MIN_VOTE else "?" for b,v in zip(mid,ordered[len(MARKER):-8]))
        mark=bool(binary.startswith(MARKER))
        crc=bool(mark and tuple(map(int,binary[-8:]))==tuple(_packet(mid)[-8:]))
        reports.append(Evidence(phase,rotation,float(np.dot(ordered[:len(MARKER)],MARK_SIGNS)/len(MARKER)),
                               average,smallest,covered,mark,crc,mid,decoded))
    return reports


def search(samples, width, strength, step=24, refinement_peaks=4):
    if width not in (8,32) or step < 2 or refinement_peaks < 1:
        raise ValueError("Sync search requires 8/32 bits and a positive search budget.")
    strength=_validate_strength(strength)
    phases={}
    def include(phase):
        if phase not in phases:
            phases[phase]=phase_evidence(samples,phase,width,strength)
    for phase in range(0,FRAME_SIZE,step):
        include(phase)
    ranks=sorted((max([r.score for r in found],default=-3),phase) for phase,found in phases.items())
    for _,phase in ranks[-refinement_peaks:]:
        for offset in range(-step//2,step//2+1):
            include((phase+offset)%FRAME_SIZE)
    return phases


def select(groups, width, threshold, packet_only=False):
    entries = groups.get(0,[]) if packet_only else [r for phase in groups.values() for r in phase]
    if not entries:
        return {**empty_result(width),"candidates":0,"crc_qualified":0,"ambiguous_payload":False}
    best=max(entries,key=lambda r:r.score)
    qualified=[r for r in entries if r.accepted(threshold)]
    distinct={r.raw for r in qualified}
    valid=len(distinct)==1
    result=(max(qualified,key=lambda r:r.score) if qualified else best).report(valid)
    return {**result, "candidates":len(entries),"crc_qualified":len(qualified),"ambiguous_payload":len(distinct)>1}


def fixed(samples,width,strength):
    try:
        report=_decode(samples,width,strength)
    except ValueError:
        return empty_result(width)
    return {**report,"verified_watermark":report["watermark"]}


def decode(samples,width,strength=.28,threshold=.90):
    """A receiver only needs the received PCM, payload width, and public settings."""
    tick=time.perf_counter()
    phases=search(samples,width,strength)
    return {**select(phases,width,threshold),"search_ms":1000*(time.perf_counter()-tick)}

def dense_fallback(samples, width, strength, coarse, threshold):
    """Gate all remaining phases only when the bounded search could not lock."""
    result = select(coarse, width, threshold)
    if result["valid"] or result["ambiguous_payload"]:
        return {**result, "dense_phases": 0, "dense_crc_qualified": 0}
    added={}
    scanned=0
    for phase in range(FRAME_SIZE):
        if phase in coarse:
            continue
        scanned+=1
        data=phase_evidence(samples,phase,width,strength,accepted_only_threshold=threshold)
        qualified=[item for item in data if item.accepted(threshold)]
        if qualified:
            added[phase]=qualified
    final=select({**coarse,**added},width,threshold)
    return {**final,"dense_phases":scanned,"dense_crc_qualified":sum(map(len,added.values()))}
