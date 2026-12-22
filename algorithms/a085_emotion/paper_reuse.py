"""Audit the R16 LibriTTS input cache. Never load a trained generator or a test utterance."""
from pathlib import Path
from collections import Counter
import csv, json, io, tarfile, hashlib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT=Path('runs/paper_baseline')
ROOT=Path('runs/r16_1217')
CACHE=ROOT/'libri_features'

def inventory():
    with (OUT/'libritts_train_clean_100.csv').open() as f:
        rows=list(csv.DictReader(f))
    seen={r['id']:int(r['frames_24k']) for r in rows if r['r16_seen']=='1'}
    assert len(rows)==33236 and len(seen)==31439
    assert {'lt_'+s for s in seen}==set(json.loads((ROOT/'libri_ready.json').read_bytes())['ids'])
    return rows,seen

def audit():
    rows,seen=inventory()
    missing=[]; bad=[]; delta=Counter(); ok=0
    for i,(uid,n) in enumerate(seen.items()):
        p=CACHE/('lt_'+uid+'.npz')
        if not p.exists():
            missing.append(uid)
            continue
        try:
            with np.load(p,allow_pickle=False) as z:
                x,b=z['x'],z['bn']
                assert x.shape==(1,(2*n+2)//3) and b.ndim==3 and b.shape[:2]==(1,256)
                assert x.dtype==b.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(b).all()
                assert abs(float(np.max(np.abs(x)))-.85)<1e-5
                delta[x.shape[1]-320*b.shape[-1]]+=1
                ok+=1
        except Exception as e:
            bad.append([uid,type(e).__name__])
        if (i+1)%5000==0: print(i+1,flush=True)
    report=dict(scope='R16 waveform + frozen BN only, shape, finite, peak, no full recomputation',
        ok=ok,missing=missing,bad=bad,samples_minus_320xBN=dict(sorted(delta.items())),
        missing_from_original_cache=len(rows)-len(seen))
    (OUT/'reuse_scan.json').write_text(json.dumps(report,indent=2))
    print(ok,len(missing),len(bad),delta.most_common(10))
    assert ok==len(seen)

def spot():
    import torch
    from dev_cache import setup
    setup()
    protocol=json.loads(Path(__file__).with_name('paper_protocol.json').read_bytes())
    with open('models/sa.jit','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==protocol['b5_local_sha256']
    rows,seen=inventory()
    # A bounded sequential sample from the original archive; includes two previously excluded durations.
    targets=[r['id'] for r in rows[:450] if r['id'] in seen][::26][:16]
    assert len(targets)==16
    for pred in [lambda n:n<.86,lambda n:n>18]:
        targets.append(next(r['id'] for r in rows if pred(int(r['frames_24k'])/24000)))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=torch.jit.load('models/sa.jit',map_location='cpu').eval()
    enc=model.bn_extractor.to(device)
    for p in enc.parameters():p.requires_grad_(False)
    del model
    output={}
    with torch.no_grad(), torch.jit.optimized_execution(False), tarfile.open('data/libritts/train-clean-100.tar.gz','r|gz',bufsize=1048576) as tar:
        for m in tar:
            uid=Path(m.name).stem
            if not (m.isfile() and m.name.endswith('.wav') and uid in targets):continue
            y,sr=sf.read(io.BytesIO(tar.extractfile(m).read()),dtype='float32')
            assert sr==24000 and y.ndim==1
            x=torch.from_numpy(resample_poly(y,2,3).copy())[None].to(device)
            x=.85*x/x.abs().amax().clamp_min(1e-5)
            b=enc.extract_bn(x).transpose(1,2).cpu().numpy()
            assert b.shape[:2]==(1,256) and b.shape[2]>0 and np.isfinite(b).all()
            r=dict(seconds=len(y)/sr,frames=b.shape[-1],cached=uid in seen)
            if uid in seen:
                with np.load(CACHE/('lt_'+uid+'.npz')) as old:
                    r.update(max_wave_delta=float(abs(x.cpu().numpy()-old['x']).max()),
                             max_bn_delta=float(abs(b-old['bn']).max()))
            output[uid]=r
            if len(output)==len(targets): break
    assert set(output)==set(targets)
    report=dict(scope='B5 extraction using R16 preprocessing, not a test of author preprocessing',device=device,rows=output)
    (OUT/'reuse_spot.json').write_text(json.dumps(report,indent=2))
    print(max(r.get('max_bn_delta',0) for r in output.values()),[r for r in output.values() if not r['cached']])
if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('Run without -O')
    {'scan':audit,'spot':spot}[sys.argv[1]]()
