from pathlib import Path
from full_model import Fig2
import torch,json,hashlib

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

HERE=Path(__file__).resolve().parent
INDEX=json.loads((HERE/'index.json').read_bytes())
def load14(root,codec,device,local=False):
    # Only allow the deployment copy for an isolated local EnCodec check.
    name='best-blend.pt' if local and codec=='encodec' else 'best.pt'
    src=root/'full10'/codec/name
    if not src.is_file():raise FileNotFoundError(f'Missing epoch 14: {src}')
    sha=digest(src)
    if sha!=INDEX[codec][name]:raise ValueError('Wrong checkpoint digest: '+str(src))
    state=torch.load(src,weights_only=True,map_location='cpu')
    plan=state['plan']
    widths=(64,128,256)+(512,)*6
    if (state['epoch'],plan['codec'],plan['bits'],tuple(plan['widths']),plan['depth'],plan['smoke'],plan['loss'],plan['seed'])!=(14,codec,10,widths,3,False,'L1',1218):
        raise ValueError('Expected full 10-bit L1 epoch 14')
    if hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()!=INDEX[codec]['plan']:
        raise ValueError('Original training manifest mismatch')
    model=Fig2(widths,3)
    model.load_state_dict(state['model'],strict=True)
    return model.to(device).eval(),plan,sha

def baseline(codec,rows):
    f=HERE/(codec+'-14.json')
    if digest(f)!=INDEX[codec]['ref']:raise ValueError('Changed reference')
    ref=json.loads(f.read_bytes())
    if len(rows)!=1310 or len(ref)!=1310:raise ValueError('Unexpected validation size')
    actual={r['name']:[r[k] for k in ('target','clean','direct','restored','blend25')] for r in rows}
    if actual!=ref:raise ValueError('Epoch 14 validation differs from archive; review before training')
