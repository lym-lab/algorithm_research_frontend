"""Fetch selected SafeSpeech dependencies, validating mirror-index checksums before use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, subprocess, hashlib
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'projects/SafeSpeech'
folders = {'OedoSoldier/Bert-VITS2-2.3':'checkpoints/base_models', 'microsoft/deberta-v3-large':'bert/deberta-v3-large','microsoft/wavlm-base-plus':'bert_vits2/slm/wavlm-base-plus','speechbrain/spkrec-ecapa-voxceleb':'encoders/spkrec-ecapa-voxceleb'}

def valid(p, item):
    if not p.is_file() or p.stat().st_size != item['size']: return False
    h = hashlib.sha256() if 'lfs' in item else hashlib.sha1(f"blob {item['size']}\0".encode())
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()==item.get('lfs',item)['oid']

def get(entry):
    repo,item = entry
    name=item['path']
    dest=BASE/folders[repo]/name
    if not dest.resolve().is_relative_to(BASE.resolve()): raise ValueError(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part=dest.with_name(dest.name+'.part')
    if not dest.exists() and not args.check:
        if not valid(part,item):
            url=f'https://hf-mirror.com/{repo}/resolve/main/{name}'
            subprocess.run(['curl','-fsSL','--max-time','100','-C','-','-o',str(part),url],check=False)
        if valid(part,item): part.rename(dest)
    ok=valid(dest,item)
    print(name,'verified' if ok else 'incomplete or mismatched',item['size'])
    return ok

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs='+',help='exact names in the model inventory')
    parser.add_argument('--repo',choices=folders,help='Select the repository for ambiguous names')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    rows=json.loads((ROOT/'results/A010/resources.json').read_bytes())
    entries=[(r['repo'],f) for r in rows if not args.repo or args.repo==r['repo'] for f in r['files'] if f['path'] in args.paths]
    if sorted(f['path'] for _,f in entries)!=sorted(args.paths): parser.error('Missing or ambiguous file name')
    with ThreadPoolExecutor(2) as pool: checks=list(pool.map(get,entries))
    raise SystemExit(0 if all(checks) else 2)
