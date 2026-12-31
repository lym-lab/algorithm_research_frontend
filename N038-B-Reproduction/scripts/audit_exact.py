"""Check the replacement waveform, paired results and functional round trips."""
import csv
import json
import numpy as np
from scipy.io import wavfile
from summarize_a48_b import ROOT, OUT, SEEDS, require, sha, write_json, table
from n038b.a48_data import CACHE, intervals, prepare_audio
from n038b.a48_eval import inventory
from n038b.a48_examples import message, A48Adapter
from n038b.security import benchmark_security
import time


def replacement():
    sid='freesound-686528'
    f=next(r for r in inventory() if r['sample_id']==sid)
    raw,x=prepare_audio(ROOT.parent/'raw'/f['source_audio_path'][9:],f)
    verified=CACHE/'validation'/(sid+'.wav')
    y=wavfile.read(verified)[1]
    require(sha(verified.read_bytes())==f['prepared_sha256'],'Invalid replacement')
    d=y.astype('i4')-x
    ranges=[dict(start=a,stop=b,different=int(np.count_nonzero(d[a:b]))) for a,b in intervals(len(d))]
    table(OUT/'replacement_intervals.csv',ranges)
    result=dict(original_local_sha256=sha(raw),verified_sha256=f['prepared_sha256'],
                samples=len(d),different=int(np.count_nonzero(d)),max_difference=int(abs(d).max()),
                affected_intervals=sum(r['different']>0 for r in ranges),
                selection_different=int(np.count_nonzero(d[130*16000:134*16000])))
    old=ROOT/'data/cache/a48/blocks'
    if old.is_dir():
        result['changed_selection_blocks']={}
        for seed in SEEDS:
            path=str(seed)+'/selection.npy'
            if (old/path).exists():
                a,b=[np.load(root/path,mmap_mode='r') for root in (old,CACHE/'blocks')]
                result['changed_selection_blocks'][str(seed)]=int(np.any(a!=b,axis=(1,2,3)).sum())
    write_json(OUT/'replacement.json',result)
    print(result)


def functional():
    rows=[]
    for seed in SEEDS:
        adapter=A48Adapter(seed)
        from curve import decode
        start=time.perf_counter()
        image,bits,key=message('roundtrip','check',0,seed)
        ok=np.array_equal(decode(bits,key),image)
        duration=time.perf_counter()-start
        packed=np.packbits(image).tobytes()
        rows.append(dict(seed=seed,method='A48 project image generation + mapping',bytes=len(packed),
                         seconds=duration,success=bool(ok)))
        for entry in benchmark_security(packed,repeats=1):
            rows.append(dict(seed=seed,method=entry.method,bytes=entry.message_bytes,
                             seconds=entry.elapsed_seconds,success=entry.success))
    require(len(rows)==50 and all(r['success'] for r in rows),'Round-trip error')
    table(OUT/'roundtrips.csv',rows)


if __name__=='__main__':
    replacement()
    functional()
