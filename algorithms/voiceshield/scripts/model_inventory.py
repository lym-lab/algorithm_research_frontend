"""Offline model inventory for local handoff. Never copy or upload weights."""
import hashlib, json
from pathlib import Path
from a010_weights import ROOT, BASE, folders, valid


def collect():
    rows=[]
    def add(group,path,record):
        if not valid(path,record): raise ValueError('Check failed: '+str(path.relative_to(ROOT)))
        with path.open('rb') as stream:
            digest=hashlib.sha256()
            for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
        rows.append(dict(project=group,file=path.relative_to(ROOT).as_posix(),bytes=record['size'],sha256=digest.hexdigest()))
    for item in json.loads((ROOT/'docs/a018-44k-tree.json').read_bytes()):
        if Path(item['path']).name in {'hparams.yaml','enc_c.ckpt','dec_c.ckpt','dec_m_0.ckpt'}:
            add('A018',ROOT/'weights/A018/Models'/item['path'],item)
    for item in json.loads((ROOT/'docs/a002-tree.json').read_bytes())['tree']:
        if item['path'] in {'model/checkpoints/generator_hubert.pth','model/checkpoints/generator_wavlm.pth'}:
            add('A002',ROOT/'projects/Mimic-Blocker'/item['path'],dict(size=item['size'],oid=item['sha']))
    required={'OedoSoldier/Bert-VITS2-2.3':{'G_0.pth'},'microsoft/deberta-v3-large':{'spm.model','pytorch_model.bin'}}
    for repo in json.loads((ROOT/'results/A010/resources.json').read_bytes()):
        for item in repo['files']:
            if item['path'] in required.get(repo['repo'],set()):
                add('A010',BASE/folders[repo['repo']]/item['path'],item)
    if len({r['file'] for r in rows})!=9: raise ValueError('Expected 9 distinct model resources')
    return {'scope':'Local CPU adapters only; excludes source, samples, environments and generated features', 'bytes':sum(r['bytes'] for r in rows),'resources':rows}

if __name__=='__main__':
    data=collect()
    out=ROOT/'docs/model_inventory.json'
    if not out.exists():
        with out.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
    if json.loads(out.read_bytes())!=data: raise ValueError('Inventory differs from existing file')
    print(len(data['resources']),data['bytes'])
