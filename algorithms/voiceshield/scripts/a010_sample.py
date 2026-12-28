"""Offline registry: one pinned, pre-aligned English LibriTTS row per local sample."""
import hashlib
import json
import re
import wave
from fetch_a010 import ROOT, DEST, INDEX

REGISTRY = ROOT/'results/A010'
DEFAULTS = {'single':'data/LibriTTS/5339/5339_14134_000091_000007.wav',
            'long':'data/LibriTTS/5339/5339_14133_000013_000000.wav'}


def _path(key):
    if not re.fullmatch('[a-z][a-z0-9_]{0,31}',key):
        raise ValueError('Invalid sample key')
    p=REGISTRY/(key+'.cleaned')
    if p.resolve().parent != REGISTRY.resolve(): raise ValueError('Invalid manifest path')
    return p


def _checked(key,source):
    if source!=DEFAULTS.get(key,source) or source not in INDEX or not re.fullmatch(r'data/LibriTTS/[0-9]+/[0-9_]+\.wav',source):
        raise ValueError('Expected a pinned LibriTTS WAV')
    cfg=json.loads((DEST/'bert_vits2/configs/libritts_bert_vits2.json').read_bytes())
    data=cfg['data']
    rows=(DEST/data['training_files']).read_text('utf8').splitlines()
    row,=[r for r in rows if r.startswith(source+'|')]
    _,sid,lang,text,phones,tones,counts=row.split('|')
    repeats=list(map(int,counts.split()))
    size=len(phones.split())
    if (lang!='EN' or not text.strip() or not 0<=int(sid)<data['n_speakers'] or not 1<=len(phones)<=384
            or min(repeats)<0 or not size==len(tones.split())==sum(repeats)):
        raise ValueError('Invalid English annotation: '+source)
    path=DEST/source
    if not path.resolve().is_relative_to((DEST/'data/LibriTTS').resolve()) or path.stat().st_size>1024**2:
        raise ValueError('Invalid audio path or size')
    raw=path.read_bytes()
    if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=INDEX[source]['sha']:
        raise ValueError('Unexpected audio digest: '+source)
    with wave.open(str(path),'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(data['sampling_rate'],1,2) or f.getnframes()<cfg['train']['segment_size']:
            raise ValueError('Need a full segment of mono PCM16 at the configured rate')
        seconds=f.getnframes()/f.getframerate()
    return row,dict(path=path,text=text,seconds=seconds,source=source)


def prepare(key,source=None):
    p=_path(key)
    if source is None:
        source=DEFAULTS.get(key) or p.read_text('utf8').split('|',1)[0]
    row,item=_checked(key,source)
    if p.exists() and p.read_text('utf8').strip()!=row: raise ValueError('Unexpected manifest: '+key)
    return p,row,item


def manifest(key):
    path,_,_=prepare(key)
    if not path.is_file(): raise FileNotFoundError(path)
    return path


def samples():
    """Discover prepared inputs without loading PyTorch in the web service."""
    choices={}
    for p in sorted(REGISTRY.glob('*.cleaned'),key=lambda p:(p.stem!='single',p.stem!='long',p.stem)):
        try:
            _,_,item=prepare(p.stem)
            if item['path'].with_suffix('.bert.pt').is_file(): choices[p.stem]=item
        except (ValueError,OSError,wave.Error,EOFError):
            continue
    return choices


def checked_feature(row):
    import torch
    source,_,_,_,phones,_,_=row.split('|')
    path=(DEST/source).with_suffix('.bert.pt')
    data=json.loads((DEST/'bert_vits2/configs/libritts_bert_vits2.json').read_bytes())['data']
    size=len(phones.split())
    feature=torch.load(path,map_location='cpu',weights_only=True)
    expected=(1024,2*size+1 if data['add_blank'] else size)
    if (not isinstance(feature,torch.Tensor) or feature.dtype!=torch.float32 or tuple(feature.shape)!=expected
            or not torch.isfinite(feature).all() or not feature.std()>0):
        raise ValueError('Invalid aligned English feature: '+source)
    return feature
