"""Separate E20 sender and receiver. No training files or reference audio needed for inference."""
from shared import BASE
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from functools import lru_cache
import json,hashlib,argparse
import numpy as np
import core,a_cpu,codec4,codec5
from frozen_interface import waveform, load_weights
from csvd20 import refine
from scipy.io import wavfile
ROOT=Path(__file__).resolve().parent
VERSION='N038-A-E20-v1'
GROUPS=('main','raw_coefficient_matrix','csvd_select','energy_guided','v4','v5')
def sha(b):return hashlib.sha256(b).hexdigest()
@lru_cache(None)
def model(group,seed):
    if group not in GROUPS or seed not in range(121,131):raise ValueError('Unsupported group or seed')
    table=json.loads((ROOT/'frozen20.json').read_text(encoding='utf8'))
    assert table['version']==VERSION and table['epoch']==20
    row=table['models'][('main' if group in ('v4','v5') else group)][str(seed)]
    base=Path(os.environ.get('N038_MODEL_DIR',Path.home()/'.n038'/'e20'))
    path=base/row['path']
    if not path.is_file():
        raise FileNotFoundError('Missing E20 model. Run install_weights.py with the local model ZIP.')
    return row,load_weights(path,row['sha256'])
def embed(samples,bits,seed,group):
    x=waveform(samples);b=np.asarray(bits)
    if b.shape!=(1024,) or not np.isin(b,[0,1]).all():raise ValueError('Need 1024 payload bits')
    row,_=model(group,seed)
    if group in ('v4','v5'):
        codec=codec4 if group=='v4' else codec5
        z,m=codec.embed(x,b);public={'map':m.hex()}
        if group=='v5':public.update(profile='N038-E20-lowband-96-v1')
    else:
        opt={'use_csvd':group in ('main','energy_guided')}
        sp=core.space(x,1024);loc=sp.decode(row['position'])
        if group=='csvd_select':loc=refine(sp.frontend,loc)
        marked,public=core.send(x,b,1024,loc,**opt)
        z=np.rint(marked*32768).astype('<i2')
    public.update(version=VERSION,epoch=20,seed=int(seed),group=group,model_sha256=row['sha256'],csvd_frame_selection=(group=='csvd_select'))
    return z,public
def extract(received,public,padded=False):
    if public.get('version')!=VERSION or public.get('epoch')!=20:raise ValueError('Unsupported protocol')
    g=public['group'];row,w=model(g,public['seed'])
    if row['sha256']!=public['model_sha256']:raise ValueError('Mismatched model')
    y=waveform(received)
    if g in ('v4','v5'):
        codec=codec4 if g=='v4' else codec5
        if g=='v5' and public.get('profile')!='N038-E20-lowband-96-v1':raise ValueError('Mismatched low-band profile')
        return codec.extract(y,bytes.fromhex(public['map']),lambda a:a_cpu.predict(a,w),padded=padded)
    z=(a_cpu.predict(core.get_input(y,public),w).ravel()>=.5).astype('u1')
    return z,z,0,0
def read(p):
    sr,x=wavfile.read(p);assert sr==16000 and x.dtype==np.int16 and x.ndim==1
    return x
def check():
    for g in GROUPS:
        for s in range(121,131):model(g,s)
    for r in json.loads((ROOT/'cases20.json').read_text()):
        z=read(ROOT/r['wav']);p=json.loads((ROOT/r['public']).read_text())
        pred,raw,steps,res=extract(z,p)
        assert sha(pred.tobytes())==r['prediction_sha256'] and sha(raw.tobytes())==r['raw_sha256']
        print('OK',p['group'],p['seed'],r['wav'],res)
if __name__=='__main__':
    a=argparse.ArgumentParser();b=a.add_subparsers(dest='cmd',required=True);b.add_parser('check')
    e=b.add_parser('embed');e.add_argument('group',choices=GROUPS);e.add_argument('seed',type=int);e.add_argument('wav');e.add_argument('bits');e.add_argument('marked');e.add_argument('public')
    f=b.add_parser('read');f.add_argument('wav');f.add_argument('public');f.add_argument('prediction');f.add_argument('--padded',action='store_true')
    q=a.parse_args()
    if q.cmd=='check':check()
    elif q.cmd=='embed':
        if Path(q.marked).exists() or Path(q.public).exists():raise FileExistsError('Choose new output paths')
        z,p=embed(read(q.wav),np.fromfile(q.bits,dtype='u1'),q.seed,q.group)
        with open(q.marked,'xb') as o:wavfile.write(o,16000,z)
        with open(q.public,'x',encoding='utf8') as o:json.dump(p,o)
    else:
        y,r,steps,res=extract(read(q.wav),json.loads(Path(q.public).read_bytes()),q.padded)
        with open(q.prediction,'xb') as o:o.write(y.tobytes())
        print('steps',steps,'residual',res)
