"""A085 independent inference runtime. No training data, scoring labels or live downloads required."""
import base64, hashlib, io, json, math, random, re, time, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch, torchaudio
from torch.nn import functional as F
from scipy.signal import resample_poly
from scipy.fft import dct, rfft, irfft
from scipy.spatial.distance import cdist
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth
import parselmouth as pm
from parselmouth.praat import call

ORDER = ['neutral','happy','sad','angry']
steps = {'A1':239700,'R16':109024}
FIXED = {'male':'8fcc2cc91a922a62','female':'3b8a5aaaec232525'}

def pros(x,n):
    s=pm.Sound(x.astype('float64'),sampling_frequency=16000)
    a=s.to_pitch(time_step=.01,pitch_floor=70,pitch_ceiling=650)
    hz=a.selected_array['frequency'];ok=hz>0
    grid=np.arange(n)*.02+.01
    f=np.full(n,7.3)
    if ok.sum()>=3:
        f=np.interp(grid,a.xs()[ok],median_filter(np.log2(hz[ok]),size=3,mode='nearest'))
    voice=np.interp(grid,a.xs(),gaussian_filter1d(ok.astype(float),.65),left=0,right=0)
    pad=np.pad(x,(80,400+max(0,320*n-len(x))))
    db=10*np.log10(np.mean(np.lib.stride_tricks.sliding_window_view(pad,480)[::320][:n]**2,axis=1)+1e-10)
    return np.stack([f,voice,(db-np.percentile(db,95)).clip(-60,6)]).astype('float32')


def unit(x):
 return np.asarray(.85*x/max(abs(x).max(),1e-7),'float32')
def pitch(p):
 ok=(p[1]>.55)&(p[2]>-32)
 return float(np.median(p[0,ok])) if ok.sum()>=4 else None
def adjust(x,y,kind):
 # x source; y selected neural waveform. No reference to transcripts, subject or labels.
 n=len(y)//320;x=np.pad(x,(0,max(0,len(y)-len(x))))[:len(y)].astype('float64')
 y=y.astype('float64')
 a,b=pros(x,n),pros(y,n)
 m,r=pitch(a),pitch(b)
 if m is None or r is None:raise ValueError('未检测到足够有声帧，请用清晰的人声')
 exc=kind in ('warp','hybrid','soft')
 if exc:
  # Source excitation, transformed tract length, partly retain source pitch register.
  q=np.clip(2**(.38*(r-m)),.83,1.20)
  hz=float(2**(m+np.clip(.56*(r-m),-.49,.55)))
  z=call(pm.Sound(x,sampling_frequency=16000),'Change gender',70,650,float(q),hz,1.0,1.).values[0]
  z=np.pad(z,(0,max(len(y)-len(z),0)))[:len(y)]
  if kind=='warp':return unit(z)
 else:
  # Pure synthetic carrier. Pitch shifts use the relative movement of the source.
  z=y
  if kind!='stress' and kind!='energy':
   snd=pm.Sound(z,sampling_frequency=16000)
   man=call(snd,'To Manipulation',.01,70,650)
   tier=call(man,'Extract pitch tier')
   times=np.array([call(tier,'Get time from index',i+1) for i in range(call(tier,'Get number of points'))])
   if len(times)>=3:
    old=np.log2([call(tier,'Get value at time',float(t)) for t in times])
    center=r+np.clip((m-r)*.32,-.20,.35)
    if kind in ('lift','rise'):center=r+np.clip((m-r)*.56,-.29,.49)
    dest=center+smooth(np.clip(a[0]-m,-.6,.6),.85)
    target=np.interp(times/.02-.5,np.arange(n),dest)
    delta=np.clip(smooth(target-old,.9),-.42,.62)
    delta*=np.interp(times/.02-.5,np.arange(n),a[1])*.8
    call(tier,'Remove points between',0.,float(snd.duration)+.01)
    for t,f in zip(times,old+delta):call(tier,'Add point',float(t),float(2**f))
    call([tier,man],'Replace pitch tier')
    z=call(man,'Get resynthesis (overlap-add)').values[0]
    z=np.pad(z,(0,max(0,len(y)-len(z))))[:len(y)]
   if kind in ('pitch','rise'):return unit(z)
 if kind in ('level','energy','lift'):
  vol=smooth(np.clip(a[2]-b[2],-14,7),1.55)
  return unit(z*10**(.68*np.interp(np.arange(len(z))/320-.5,np.arange(n),vol)/20))
 def transform(x):
  f,t,h=signal.stft(x,16000,nperseg=512,noverlap=384,nfft=1024)
  p=abs(h)**2
  d=10*np.log10(p.sum(0)+1.e-10)
  env=10*np.log10(smooth(p,10,axis=0)+1.e-10)
  return h,d-np.percentile(d,95),env-d[None]
 h,e,env=transform(z)
 _,se,src=transform(x)
 _,ye,tgt=transform(y)
 gate=np.clip((ye+45)/20,0,1)*np.clip((se+45)/20,0,1)
 if exc:
  # Borrow smooth timbre from the synthetic speech; do not mix two waveforms.
  w=.72 if kind=='hybrid' else .36
  delta=w*smooth(np.clip(tgt-env,-14,14),1.5,axis=1)*gate[None]
 else:
  delta=.62*smooth(np.clip(src-env,-9,9),2.8,axis=1)*gate[None]
  delta-=np.mean(delta,axis=1,keepdims=True)
 amp=smooth(np.clip(se-e,-25,8),2.7)
 g=h*10**(delta/20)
 g*=np.linalg.norm(h,axis=0)/(np.linalg.norm(g,axis=0)+1e-9)
 g*=10**((.76*amp)/20)
 out=signal.istft(g,16000,nperseg=512,noverlap=384,nfft=1024)[1][:len(y)]
 assert np.isfinite(out).all() and abs(out).max()>1e-7
 return unit(out)



def features(y):
    # Relative activity threshold and autocorrelation pitch. Only last feature uses absolute gain.
    y=y-y.mean()
    level=10*np.log10(np.mean(y*y)+1e-20)
    y=y/(abs(y).max()+1e-15)
    frames=np.lib.stride_tricks.sliding_window_view(y,640)[::160]
    db=10*np.log10(np.mean(frames**2,axis=1)+1e-14)
    active=db>db.max()-32
    f=frames[active]
    ac=irfft(abs(rfft(f,n=2048))**2)
    lag=ac[:,35:230].argmax(axis=1)+35
    conf=ac[np.arange(len(lag)),lag]/ac[:,0]
    pitch=12*np.log2(16000/lag[conf>.35]/100)
    if len(pitch)<5: pitch=np.zeros(5)
    spec=abs(rfft(f*np.hanning(640)))**2
    ratio=10*np.log10((spec[:,60:240].sum()+1e-12)/(spec[:,3:60].sum()+1e-12))
    span=lambda z: np.percentile(z,90)-np.percentile(z,10)
    return [len(f)/100,active.mean(),span(db[active]),db[active].std(),
            np.mean(conf>.35),np.median(pitch),span(pitch),pitch.std(),ratio,level]



def descriptor(y):
    base=features(y)[:-1]
    y=y-y.mean()
    y=y/(abs(y).max()+1e-9)
    x=np.lib.stride_tricks.sliding_window_view(y,400)[::160]
    p=np.mean(x**2,1)
    x=x[p>p.max()*.001]
    sp=abs(np.fft.rfft(x*np.hanning(400),512))**2
    hz=np.linspace(0,8000,257)
    cuts=700*(np.exp(np.linspace(np.log(1+60/700),np.log(1+7800/700),32))-1)
    bank=np.stack([np.maximum(0,np.minimum((hz-a)/(b-a),(c-hz)/(c-b))) for a,b,c in zip(cuts,cuts[1:],cuts[2:])])
    cep=dct(np.log(sp@bank.T+1e-8),axis=1,norm='ortho')[:,1:14]
    return np.r_[base,cep.mean(0),cep.std(0),np.diff(cep,axis=0).std(0)]

def train(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(.00001)
    a=(x-center)/scale
    def kernel(z):
        d=cdist((z-center)/scale,a,'sqeuclidean')
        return np.exp(-d/(2*x.shape[1]))
    targets=np.eye(4)[y]
    reg=.25*np.bincount(y)[y]/len(y)*4
    w=np.linalg.solve(kernel(x)+np.diag(reg),targets)
    return lambda z:kernel(z)@w



def words(s): return re.findall(r"[a-z]+(?:'[a-z]+)?",s.lower().replace('’',"'"))
def edits(a,b):
    row=list(range(len(b)+1))
    for x in a:
        new=[row[0]+1]
        for i,y in enumerate(b):
            new.append(min(row[i+1]+1,new[i]+1,row[i]+int(x!=y)))
        row=new
    return row[-1]



def choose(r):
 def dist(k):
  a,b=words(r['src']),words(r[k])
  return edits(a,b)
 best=min((k for k in r if k!='src'),key=dist)
 if len(words(r['src']))<2 or dist('base')==0 or dist(best)>=dist('base'):return 'base'
 return best


def decode(raw):
 if len(raw)>5500000 or raw[:4]!=b'RIFF' or raw[8:12]!=b'WAVE':raise ValueError('请选择 5 MB 内的 WAV 文件。')
 with sf.SoundFile(io.BytesIO(raw)) as f:
  sr=f.samplerate
  if not 8000<=sr<=96000 or not 1<=f.channels<=2 or not .9<=len(f)/sr<=10:raise ValueError('请提供 0.9–10 秒的单声道或双声道 WAV。')
  x=f.read(dtype='float32',always_2d=True).mean(1)
 if sr!=16000:
  g=math.gcd(16000,sr);x=resample_poly(x,16000//g,sr//g)
 if not np.isfinite(x).all() or x.std()<1.e-5:raise ValueError('录音是静音或损坏，请重新选择。')
 return x
def pcm(y):return np.clip(np.floor(y*32768),-32768,32767).astype('float32')/32768.
def aswav(y):
 b=io.BytesIO();sf.write(b,y,16000,format='WAV',subtype='PCM_16')
 return base64.b64encode(b.getvalue()).decode()
class Engine:
 def __init__(self,path,device):
  torch.set_num_threads(3)
  torch._C._jit_set_autocast_mode(False)
  torch._C._jit_set_profiling_executor(False)
  torch._C._jit_set_profiling_mode(False)
  self.device=device
  p=Path(path)
  with p.open('rb') as f:self.runtime_sha=hashlib.file_digest(f,'sha256').hexdigest()
  if self.runtime_sha!=p.with_suffix('.sha256').read_text(encoding='ascii').split()[0]:
   raise ValueError('推理包校验失败，请重新复制。')
  with zipfile.ZipFile(p) as z:
   def mod(name,dev=device):
    return torch.jit.load(io.BytesIO(z.read(name+'.jit')),map_location='cpu').eval().to(dev)
   meta=json.loads(z.read('model.json'))
   if meta['steps']!=steps or meta['version']!=1:raise ValueError('推理包版本不正确。')
   self.digest=meta['sha']
   self.bank=meta['pool']
   self.pool=sorted(self.bank)
   self.refs={u:z.read('refs/'+u+'.wav') for u in self.pool}
   with np.load(io.BytesIO(z.read('fit.npz'))) as f:self.classify=train(f['tr'],f['y'])
   self.a=mod('a1')
   self.v=mod('r16')
   self.astyle=mod('style_a','cpu')
   self.rstyle=mod('style_r','cpu')
   self.cpu=mod('bn','cpu')
   self.enc=self.cpu if device=='cpu' else mod('bn')
   spec=torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
   self.labels=spec.get_labels()
   self.ctc=torchaudio.models.wav2vec2_model(**spec._params)
   self.ctc.load_state_dict(torch.load(io.BytesIO(z.read('ctc.pt')),weights_only=True,map_location='cpu'))
   self.ctc.eval().requires_grad_(False).to(device)
 def text(self,x):
  t=torch.from_numpy(x/(abs(x).max()+1.e-6)).to(self.device)[None]
  idx=self.ctc(t)[0][0].argmax(-1).unique_consecutive().tolist()
  return ''.join(self.labels[i] for i in idx if i).replace('|',' ').strip()
 def classify1(self,x):
  q=descriptor(x.astype('float64'))
  if not np.isfinite(q).all():raise ValueError('请使用清晰、连续的人声。')
  return ORDER[int(self.classify(q[None]).argmax())]
 def style(self,model,t):
  t=unit(t)
  if model=='R16':
   return self.rstyle(torch.from_numpy(t)[None]).to(self.device)
  n=(len(t)+319)//320
  z=np.pad(t,(352,352+320*n-len(t)),mode='reflect')
  return self.astyle(torch.from_numpy(z)[None,None],torch.tensor([n])).to(self.device)
 def encode(self,x):
  return self.enc.extract_bn(torch.from_numpy(unit(x))[None].to(self.device)).transpose(1,2).float().contiguous()
 def gen(self,model,b,s):
  z=torch.cat([b,s[:,:,None].expand(len(b),-1,b.size(-1))],1)
  ys=self.a(z)[:,0] if model=='A1' else self.v(z)[0].reshape(len(b),-1)[:,:b.size(-1)*320]
  y=ys.cpu().numpy()
  if not np.isfinite(y).all() or np.min(np.max(abs(y),1))<1.e-6:raise ValueError('该音频未产生有效输出。')
  return [pcm(unit(q)) for q in y]
 @torch.inference_mode()
 def run(self,x,model,key,mode,seed,variant):
  tic=time.monotonic()
  if model not in steps or mode not in ('auto','male','female','strong') or variant not in ('none','level','pitch','energy') or not 0<=seed<=9999:raise ValueError('参数无效')
  pred=self.classify1(x)
  if mode in FIXED:
   ref=FIXED[mode]
  else:
   group=[u for u in self.pool if self.bank[u]['emotion']==pred]
   if not group:raise ValueError('没有匹配的参考。')
   if mode=='strong':group=sorted(group,key=lambda u:self.bank[u]['strength'],reverse=True)[:3]
   ref=random.Random(seed).choice(group)
  assert ref in self.pool
  t=decode(self.refs[ref])
  s=self.style(model,t)
  b=self.cpu.extract_bn(torch.from_numpy(unit(x))[None]).transpose(1,2).float().contiguous().to(self.device)
  n=b.shape[-1]
  text=self.text
  raw=self.gen(model,b,s)[0]
  txt={'src':text(x),'base':text(raw)};outs={'base':raw}
  if txt['src']!=txt['base']:
   def stretch(a):
    h=self.encode(resample_poly(x,a,100))
    return F.interpolate(h,size=n,mode='linear',align_corners=False)
   sh,lo,sl=[stretch(a) for a in (92,112,128)]
   codes={'mean':(2*b+lo+sh)/4,'down':lo,'up':sh,'longmix':(b+lo+sl)/3,'slow':sl}
   for k,y in zip(codes,self.gen(model,torch.cat(list(codes.values())),s)):
    outs[k]=y;txt[k]=text(y)
  choice=choose(txt);y=outs[choice]
  warning=''
  try:z=None if variant=='none' else adjust(x,y,variant)
  except (ValueError,RuntimeError,ArithmeticError):z=None;warning='无稳定音高，跳过语气实验。'
  clips={'source':x,'reference':t,'base':raw,'auto':y}
  if z is not None:clips['expr']=z
  # Equal RMS across the group and no clipping. Output files live in the page only.
  clips={k:v/max(np.std(v),1e-7) for k,v in clips.items()}
  gain=min(.065,.89/max(abs(q).max() for q in clips.values()))
  wavs={k:aswav(q*gain) for k,q in clips.items()}
  meta=dict(model=model,step=steps[model],sha256=self.digest[model],reference=ref,mode=mode,seed=seed,
       preset=key,emotion=pred,selected=choice,transcripts=txt,variant=variant,source_excitation=variant in ('warp','hybrid','soft'),
       seconds=round(time.monotonic()-tic,2),warning=warning,input_pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
       sr=16000,license='Reference: RAVDESS, Livingstone and Russo, doi:10.5281/zenodo.1188976 CC BY-NC-SA 4.0')
  return dict(wav=wavs,report=meta)
