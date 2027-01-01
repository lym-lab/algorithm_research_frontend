from pathlib import Path
from functools import lru_cache
import hashlib
import torch
from full_model import Fig2
RELEASE = {
 'encodec': (14, '005d2f2f765bc708c50b8d196c07f09818f46e6f9f84ebce5704d0587ca385f1'),
 'dac': (6, '0454491eabb0b7dc8ca967719449f55d6da2cb72037075a456d62803717b0d99')
}
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

EXACT13='af6ea8ca84dcbbe2cf16ae596efdcfb9345204e6db36bfab346d5a2f2e431993'
@lru_cache(maxsize=2)
def load_full(codec,device='cpu',exact13=False):
 epoch,expected=RELEASE[codec]
 path=Path('full10')/codec/'best-blend.pt'
 if exact13:
  epoch,expected=13,EXACT13
  path=path.with_name('best-exact.pt')
 if not path.is_file() or digest(path)!=expected:
  raise ValueError('全量恢复权重缺失或校验失败，请检查 '+codec)
 state=torch.load(path,map_location='cpu',weights_only=True)
 p=state['plan']
 widths=(64,128,256)+(512,)*6
 if (state['epoch'],p['codec'],p['bits'],tuple(p['widths']),p['depth'],p['smoke'],len(p['files']['train']),len(p['files']['val']))!=(epoch,codec,10,widths,3,False,10480,1310):
  raise ValueError('全量模型训练配置不匹配')
 m=Fig2(widths,3)
 m.load_state_dict(state['model'],strict=True)
 return m.to(device).eval()
FINAL = {('dac', 20): '3e911e8f35b61ba03241fe189791a841be6071c38e9587d94888b1cd2bbb3c3f', ('dac', 16): '3545821e714908cfa1f96bf3f7a5c1cd108ccf5984b7fa4608eccf43325199b1', ('encodec', 20): 'e76d355ee803c9f35a8fe4534f7dc1babf933a5afe66e1d02b53510e719ccaa8'}

@lru_cache(maxsize=2)
def load_version(codec,device,epoch):
 if codec=='encodec' and epoch==13:
  return load_full(codec,device,True),EXACT13
 if epoch==RELEASE[codec][0]:
  return load_full(codec,device), RELEASE[codec][1]
 expected=FINAL.get((codec,epoch))
 path=Path('full10')/codec/f'l1_{epoch}.pt'
 if not expected or not path.is_file() or digest(path)!=expected:
  raise ValueError('请核对模型版本与权重校验值')
 state=torch.load(path,map_location='cpu',weights_only=True)
 s=state['spec']
 if (state['epoch'],s['arm'],s['codec'],s['base_epoch'],s['local_check'],s['weight'])!=(epoch,'l1',codec,14,False,0):
  raise ValueError('训练配置不匹配')
 model=Fig2((64,128,256)+(512,)*6,3)
 model.load_state_dict(state['model'],strict=True)
 return model.to(device).eval(),expected

if __name__=='__main__':
 import sys
 torch.set_num_threads(3)
 with torch.inference_mode():
  m=load_full(sys.argv[1])
  y=m(torch.zeros(1,1,512,512))
  assert y.shape==(1,1,512,512) and torch.isfinite(y).all()
  print('verified',sys.argv[1],RELEASE[sys.argv[1]],sum(p.numel() for p in m.parameters()))
