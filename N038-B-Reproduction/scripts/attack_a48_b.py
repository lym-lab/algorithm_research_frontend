"""Run matched 1024-bit traditional and neural controls over A48 validation."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48 import A48Adapter
from n038b.a48_data import SEEDS, OUT, load_inputs, intervals, write_json, sha, require
from n038b.a48_examples import comparisons, message, image_errors, input_id
from n038b.audio import resolve_ffmpeg
from n038b.baselines import a48_rate as wm
from n038b.attacks import EXTENDED, extended_variants, pcm16_quantize

ATTACK_PROTOCOL = 'a48-pcm16-prepost-v2'


def variants(x,attacks,ffmpeg):
    yield 'main',x
    yield 'attack_filter',attacks.lowpass(x,4000)
    for name,y in [('attack_time_scale',attacks.time_stretch(x,1.05)),
                   ('attack_mp3',attacks.mp3(x,64,ffmpeg=ffmpeg))]:
        yield name,np.pad(y[:len(x)],(0,max(0,len(x)-len(y))))


def job(seed,kind,extended=False,reuse=False):
    adapter=A48Adapter(seed)
    plan,audio=load_inputs()
    ident=input_id(plan,adapter)
    attacks=importlib.import_module('n038.attacks')
    ffmpeg=resolve_ffmpeg()
    out=OUT/('extended' if extended else 'robustness')/kind/f'seed{seed}.json'
    spec=dict(seed=seed,input_id=ident,method=kind,version=wm.VERSION if kind in wm.METHODS else 'a48-dcnn-v1',
              protocol=ATTACK_PROTOCOL,quantization='a48_pcm16_floor_32768',
              alignment='fixed_origin_no_receiver_resync',
              codec_sha256=sha(Path(ffmpeg).read_bytes()))
    if extended:
        spec.update(conditions=list(EXTENDED),randomization='sha256(seed|sid|start) first 8 bytes little-endian')
    if kind=='neural':
        import torch
        from run_a48_b import load_best
        torch.set_num_threads(1)
        folder=OUT/'runs/dcnn'/f'seed{seed}'
        fit=json.loads((folder/'report.json').read_text(encoding='utf8'))
        require(fit['input_id']==ident,'DCNN data mismatch')
        spec['weights']=sha((folder/fit['weights']).read_bytes())
        require(spec['weights']==fit['checkpoint_sha256'],'DCNN weight mismatch')
        model,_=load_best(folder/fit['weights'])
        model.to(memory_format=torch.channels_last)
    report=json.loads(out.read_text(encoding='utf8')) if out.exists() else dict(spec=spec,segments=[],elapsed_s=0.)
    require(report['spec']==spec,'Incompatible previous scan')
    prior=None
    if reuse and not extended and kind=='neural':
        old=OUT.parent/'a48'/'robustness'/kind/out.name
        if old.exists():
            old_bytes=old.read_bytes()
            candidate=json.loads(old_bytes)
            if candidate['complete'] and all(candidate['spec'][k]==v for k,v in spec.items() if k!='input_id'):
                prior=candidate['segments']
                report['prior_sha256']=sha(old_bytes)
    prev=report['elapsed_s']
    t=time.monotonic()
    i=0
    for rec in plan:
        if rec['split']!='validation':
            continue
        sid=rec['id']
        for start,stop in intervals(rec['samples']):
            i+=1
            if i<=len(report['segments']):
                row=report['segments'][i-1]
                require((row['id'],row['start'],row['stop'])==(sid,start,stop),'Wrong resume point')
                continue
            x=audio[sid][start:stop]/32768.
            _,bits,_=message(sid,'validation',start,seed)
            if kind=='neural':
                pcm,public=adapter.embed(x,bits)
                marked=pcm16_quantize(pcm.astype('d')/32768)
            else:
                marked=pcm16_quantize(wm.embed(x,bits,kind,seed))
            row=dict(id=sid,start=start,stop=stop,verified_export=rec['verified_export'],
                     selection_overlap=start<134*16000 and stop>130*16000,
                     target_digest=sha(bits.tobytes()),marked_digest=sha(marked.tobytes()),
                     signal_energy=float(x@x),error_energy=float((marked-x)@(marked-x)),
                     results={})
            if prior is not None:
                before=prior[i-1]
                keys=('id','start','stop','target_digest','marked_digest','signal_energy','error_energy')
                if rec['id']!='freesound-686528' and all(row[k]==before[k] for k in keys):
                    row.update(results=before['results'],reused=True)
                    report['segments'].append(row)
                    continue
            if extended:
                row['rng']=int.from_bytes(bytes.fromhex(sha(f'{seed}|{sid}|{start}'.encode()))[:8],'little')
                conditions=extended_variants(marked,row['rng'])
            else:
                conditions=variants(marked,attacks,ffmpeg)
            for condition,received in conditions:
                received=pcm16_quantize(received)
                require(len(received)==len(x) and np.isfinite(received).all(),'Invalid received signal')
                if kind=='neural':
                    # Filtering may overshoot unity. A's attack driver calls core.get_input
                    # on floating-point samples directly, without PCM clipping.
                    core=importlib.import_module('core')
                    blocks=np.ascontiguousarray(core.get_input(received,public).transpose(0,3,1,2))
                    with torch.inference_mode():
                        dcnn=(model(torch.from_numpy(blocks)).numpy().ravel()>=0).astype('u1')
                    frozen=(adapter.api.predict(blocks,adapter.weights).ravel()>=.5).astype('u1')
                    predictions={'a_local':frozen,'dcnn':dcnn}
                else:
                    predictions={kind:wm.extract(received,kind,seed)}
                for model_name,pred in predictions.items():
                    c=comparisons(bits,pred)
                    row['results'].setdefault(model_name,{})[condition]=dict(
                        **c,errors=c['fp']+c['fn'],pixel_errors=image_errors(pred,sid,start,seed))
            report['segments'].append(row)
            if i%40==0 or i==344:
                report.update(elapsed_s=prev+time.monotonic()-t,complete=i==344)
                write_json(out,report)
    require(i==len(report['segments'])==344,'Missing intervals')
    report.update(complete=True,reused_segments=sum(bool(row.get('reused')) for row in report['segments']))
    write_json(out,report)
    return kind,seed,round(report['elapsed_s'],1)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--methods',nargs='+',choices=(*wm.METHODS,'neural'),default=list(wm.METHODS))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--reuse-verified',action='store_true')
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(job,s,k,a.extended,a.reuse_verified) for s in dict.fromkeys(a.seeds) for k in dict.fromkeys(a.methods)]
        for j in as_completed(jobs):
            print(j.result(),flush=True)
