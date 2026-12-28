"""Blind decode: only WAV inputs, no payload or reference file."""
import argparse, json, sys
from pathlib import Path
from functools import partial
from unittest.mock import patch
import numpy as np
import soundfile as sf
from check_a018 import ROOT, ready_44k


def load_model():
    if not ready_44k():
        raise ValueError('Missing or mismatched 44.1k inference files')
    sys.path.insert(0, str(ROOT/'projects/silentcipher/src'))
    import silentcipher, torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ckpt = ROOT/'weights/A018/Models/44_1_khz/73999_iteration'
    with patch.object(torch,'load',partial(torch.load, weights_only=True)):
        return silentcipher.get_model(model_type='44.1k', ckpt_path=str(ckpt), config_path=str(ckpt/'hparams.yaml'), device='cpu')


def encode_aligned(net, x, sr, msg):
    y,_=net.encode_wav(x.copy(),sr,msg,calc_sdr=False,disable_checks=False)
    extra=len(y)-len(x)
    if extra not in (0,1):
        raise ValueError('重采样后长度异常。')
    y=y[:len(x)]
    sdr=net.sdr(x,y)
    if not np.isfinite(y).all() or not np.isfinite(sdr):
        raise ValueError('输出异常，未生成文件。')
    return y,float(sdr),extra


def decode_checked(net,x,sr):
    r=net.decode_wav(x,sr,phase_shift_decoding=False)
    if not r.get('status'):
        return r
    if len(r['messages'])==1:
        msg=r['messages'][0]
        if len(msg)==5 and all(isinstance(v,(int,np.integer)) and 0<=v<=255 for v in msg):
            return r
    return dict(status=False,invalid_candidate=True,messages=[],confidences=[])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    model = load_model()
    results = []
    for path in args.audio:
        x,sr = sf.read(path,dtype='float32')
        if x.ndim!=1 or not np.isfinite(x).all() or not np.any(x):
            parser.error('Expected finite non-silent mono sound')
        result = decode_checked(model,x,sr)
        results.append(dict(file=path.name,rate=sr,frames=len(x),result=result))
    text = json.dumps(results,indent=2,allow_nan=False,default=lambda v:np.asarray(v).tolist())
    print(text)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:
            f.write(text)
