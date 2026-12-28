"""Fetch selected SafeSpeech blobs without executing upstream code."""
from pathlib import Path
import json, hashlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
TREE = json.loads((ROOT/'docs/a010-tree.json').read_bytes())
REV = '3345f42e2891d116acbb8f3c5a49bb0c7534fc6e'
if TREE['sha'] != REV or TREE['truncated']: raise ValueError('Unexpected tree')
INDEX = {x['path']:x for x in TREE['tree'] if x['type']=='blob'}
DEST = ROOT/'projects/SafeSpeech'

def fetch(p):
    meta = INDEX[p]
    path = DEST/p
    if not path.resolve().is_relative_to(DEST.resolve()): raise ValueError(p)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        result = subprocess.run(['curl','-fsSL','--max-time','30',f'https://raw.githubusercontent.com/wxzyd123/SafeSpeech/{REV}/{p}'],capture_output=True)
        if result.returncode:
            import base64
            fallback = subprocess.run(['curl','-fsSL','--max-time','95',f'https://api.github.com/repos/wxzyd123/SafeSpeech/git/blobs/{meta["sha"]}'],capture_output=True)
            if fallback.returncode:
                print(p,fallback.stderr.decode(errors='replace'));return False
            data = base64.b64decode(json.loads(fallback.stdout)['content'])
        else:
            data = result.stdout
    else:
        data = path.read_bytes()
    if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=meta['sha']: raise ValueError('Hash mismatch: '+p)
    if not path.exists():
        with path.open('xb') as f: f.write(data)
    print('OK',p);return True

if __name__=='__main__':
    paths=sys.argv[1:] or (ROOT/'envs/a010-source.txt').read_text('utf8').splitlines()
    if not paths or len(set(paths))!=len(paths) or not set(paths)<=INDEX.keys():
        raise ValueError('Invalid source manifest')
    with ThreadPoolExecutor(3) as pool: results=list(pool.map(fetch,paths))
    sys.exit(0 if all(results) else 2)
