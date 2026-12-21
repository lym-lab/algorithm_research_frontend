"""Restore the exact FMA split from a local fma_small.zip without extracting other entries."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from contextlib import nullcontext

def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',nargs='?',type=Path,help='Path to fma_small.zip. Omit for verification only.')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--eval-only',action='store_true')
    a=p.parse_args()
    root=Path('data/pilot' if a.pilot else 'data/fma2200')
    rows=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    seen={}
    count=0
    with (ZipFile(a.archive) if a.archive else nullcontext()) as z:
        for r in rows:
            track,split=r['track'],r['split']
            if not track.isdigit() or len(track)!=6 or split not in ('training','validation','test'):
                raise ValueError(track)
            if not a.pilot and seen.setdefault(r['artist_id'],split)!=split:
                raise ValueError('Split overlap')
            if a.eval_only and split=='training':continue
            path=root/split/(track+'.mp3')
            missing=not path.exists()
            if missing and not z:raise FileNotFoundError(path)
            data=z.read(f'fma_small/{track[:3]}/{track}.mp3') if missing else path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=r['sha256']: raise ValueError(f'Hash mismatch: {path}')
            if missing:
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f:f.write(data)
            count+=1
    print(count,'verified',root)

if __name__=='__main__':main()
