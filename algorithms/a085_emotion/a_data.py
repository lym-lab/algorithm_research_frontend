"""Train-only sampler and fixed diagnostic development utterances for A."""
import csv,json,hashlib,random
from pathlib import Path
import torch,numpy as np,soundfile as sf
from paper_reuse import inventory,CACHE,OUT

ALT=Path("runs/alternative_corpora")
RUN=ALT/"A1"
SEED=851217
def read(p):return json.loads(Path(p).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Pool:
    def __init__(self):
        complete=read(ALT/"libri_complete.json")
        assert complete['combined']==33236 and complete['extra']==1797
        assert complete['b5']==read(Path(__file__).with_name('paper_protocol.json'))['b5_local_sha256']
        assert sha(ALT/"train4.csv")==read(ALT/"inventory.json")['train4_sha256']
        rows,seen=inventory()
        self.items=[]
        for row in rows:
            uid=row['id']
            location=CACHE if uid in seen else ALT/"libri_extra"
            self.items.append(('lt',uid,location/('lt_'+uid+'.npz')))
        with (ALT/'train4.csv').open() as f:
            for row in csv.DictReader(f):
                uid=row['uid']
                self.items.append((row['source'],uid,Path('runs/night/features')/(uid+'.npz')))
        self.n=len(self.items)
        assert self.n==37093 and len({r[1] for r in self.items})==self.n
        self.signature=hashlib.sha256((''.join(sha(p) for p in [
            ALT/'train4.csv',OUT/'libritts_train_clean_100.csv',ALT/'libri_complete.json'])).encode()).hexdigest()
        self.orders={}
    def order(self,ep):
        if ep not in self.orders:
            order=list(range(self.n))
            random.Random(SEED+ep).shuffle(order)
            self.orders={ep:order}
        return self.orders[ep]
    def ids(self,step):
        ep,j=divmod(16*step,self.n)
        idx=self.order(ep)[j:j+16]
        if len(idx)<16:idx+=self.order(ep+1)[:16-len(idx)]
        return idx
    def batch(self,step):
        rows=[]
        idx=self.ids(step)
        for j in idx:
            with np.load(self.items[j][2],allow_pickle=False) as z:
                rows.append((z['x'],z['bn']))
        return assemble(rows,SEED+step),idx

def assemble(rows,seed=None):
    # Reflect each real boundary separately before batch padding. No pitch, ID or labels.
    lens=[(x.shape[-1]+319)//320 for x,_ in rows]
    n=min(26,min(min(x.shape[-1]//320,b.shape[-1]) for x,b in rows))
    assert n>=2
    padded=np.zeros((len(rows),1,max(lens)*320+704),np.float32)
    real=[];bn=[]
    rng=random.Random(seed)
    for i,(x,b) in enumerate(rows):
        size=lens[i]*320
        padded[i,:,:size+704]=np.pad(x,((0,0),(352,352+size-x.shape[-1])),mode='reflect')
        maximum=min(x.shape[-1]//320,b.shape[-1])-n
        start=rng.randint(0,maximum) if seed is not None else maximum//2
        real.append(x[:,320*start:320*(start+n)])
        bn.append(b[0,:,start:start+n])
    return tuple(torch.from_numpy(v).cuda() for v in (np.stack(real),np.stack(bn),padded,np.array(lens,dtype=np.int64)))

def dev():
    ids=read("runs/r16_1217/preview/selection.json")["ids"]
    allowed=set(read("data/dev.json"))
    assert len(ids)==9 and set(ids)<=allowed
    ids=ids+sorted(allowed-set(ids))[:7]
    pairs=[]
    for uid in ids:
        a,sr=sf.read('data/audio/'+uid+'.wav',dtype='float32')
        assert sr==16000 and a.ndim==1
        x=.85*a[None]/max(1e-5,float(abs(a).max()))
        with np.load('runs/dev/features/'+uid+'.npz') as z:
            pairs.append((x,z['bn']))
    return ids,pairs
