from pathlib import Path
import sys
import itertools
import math
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.encryption import grp_permutation, encrypt, decrypt
from src.secret_sharing import split_secret, recover_secret
from src.metrics import entropy, ber, nc

INPUT = ROOT / 'data' / 'watermarks'
OUT = ROOT / 'results' / 'paper_security_experiment'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ['airplane','baboon','barbara','boat','cameraman','elaine','lena','man','peppers']
SIZES = [64,128,256]
THRESHOLDS = [(2,4),(4,8)]
KEY1, KEY2, SEED = 173,91,42
DIRECTIONS = ['Horizontal','Vertical','Diagonal']

def pairs(a):
    a = np.asarray(a,dtype=np.float64)
    return [(a[:,:-1].ravel(),a[:,1:].ravel()),
            (a[:-1,:].ravel(),a[1:,:].ravel()),
            (a[:-1,:-1].ravel(),a[1:,1:].ravel())]

def corr(x,y):
    if np.std(x)==0 or np.std(y)==0:
        return np.nan
    return float(np.corrcoef(x,y)[0,1])

def savefig(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=200,bbox_inches='tight')
    plt.close(fig)

def gallery(stages,name):
    fig,axes=plt.subplots(1,len(stages),figsize=(2.1*len(stages),2.8),squeeze=False)
    for ax,(label,a) in zip(axes.flat,stages):
        ax.imshow(a,cmap='gray',vmin=0,vmax=256 if label.startswith('Share') else 255)
        ax.set_title(label); ax.axis('off')
    savefig(fig,name)

def figures(stages):
    fig,axes=plt.subplots(len(stages),1,figsize=(8,1.9*len(stages)),squeeze=False)
    for ax,(label,a) in zip(axes.flat,stages):
        bins=257 if label.startswith('Share') else 256
        counts=np.bincount(a.ravel().astype(np.int64),minlength=bins)
        ax.bar(np.arange(bins),counts,width=1)
        ax.set_title(label); ax.set_xlim(-1,257); ax.set_ylabel('Count')
    axes[-1,0].set_xlabel('Pixel value (256 retained in shares)')
    savefig(fig,'elaine_256_histograms.png')
    fig,axes=plt.subplots(len(stages),3,figsize=(10,2.7*len(stages)),squeeze=False)
    for i,(label,a) in enumerate(stages):
        for j,(x,y) in enumerate(pairs(a)):
            # Deterministic display subsample; coefficients use all pairs.
            ids=np.random.default_rng(123).choice(len(x),min(3000,len(x)),replace=False)
            ax=axes[i,j]; ax.scatter(x[ids],y[ids],s=2,alpha=.3)
            ax.set(xlim=(0,257),ylim=(0,257),title=f'{label} / {DIRECTIONS[j]}\nr={corr(x,y):.4f}')
    savefig(fig,'elaine_256_adjacent_scatter.png')
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar([s[0] for s in stages],[entropy(s[1]) for s in stages]); ax.axhline(8,ls='--',color='gray',label='8-bit maximum')
    ax.axhline(math.log2(257),ls=':',color='black',label='GF(257) maximum'); ax.set_ylabel('Entropy (bits)'); ax.legend(); ax.tick_params(axis='x',rotation=30)
    savefig(fig,'elaine_256_entropy.png')

stats=[]; recovery=[]; hist=[]
for name,size in itertools.product(NAMES,SIZES):
    path=INPUT/f'{name}_{size}.png'
    if not path.is_file(): raise FileNotFoundError(path)
    original=np.asarray(Image.open(path).convert('L'),dtype=np.uint8)
    assert original.shape==(size,size),path
    grp=grp_permutation(original,KEY1)
    enc=encrypt(original,KEY1,KEY2)
    for k,n in THRESHOLDS:
        shares=split_secret(enc,k=k,n=n,seed=SEED)
        assert shares.shape==(n,size,size) and np.max(shares)<=256
        secret=recover_secret(shares[:k],list(range(1,k+1)),k=k)
        invalid=int(np.count_nonzero(secret==256))
        restored=decrypt((secret%256).astype(np.uint8),KEY1,KEY2)
        exact=bool(np.array_equal(original,restored) and invalid==0)
        base=dict(Image=name,Size=size,K=k,N=n)
        recovery.append(dict(**base,BER=ber(original,restored),NC=nc(original,restored),Exact=exact,Invalid=invalid,EntropyDelta=float(entropy(enc)-entropy(original))))
        stages=[('Original',original),('GRP',grp),('GRP_XOR',enc)]+[(f'Share{i+1}',s) for i,s in enumerate(shares)]+[('Recovered',restored)]
        for label,a in stages:
            h=entropy(a)
            stats.append(dict(**base,Stage=label,Entropy=h,MaxEntropy=math.log2(257) if label.startswith('Share') else 8.,Count256=int(np.count_nonzero(a==256)),**dict(zip(DIRECTIONS,[corr(x,y) for x,y in pairs(a)]))))
            for val,count in enumerate(np.bincount(a.ravel().astype(np.int64),minlength=257 if label.startswith('Share') else 256)):
                hist.append(dict(**base,Stage=label,Value=val,Count=int(count)))
        if (name,size) in [('lena',64),('peppers',128),('baboon',256)] and (k,n)==(2,4):
            gallery([s for s in stages if s[0]!='GRP'],f'{name}_{size}_gallery.png')
        if (name,size,k,n)==('elaine',256,2,4):
            figures([s for s in stages if s[0] not in ('GRP','Recovered')])
        print(f'{name}_{size} ({k},{n}) BER={ber(original,restored):.8f} Exact={exact} EntropyDelta={entropy(enc)-entropy(original):.3e}',flush=True)

stats=pd.DataFrame(stats); rec=pd.DataFrame(recovery)
stats.to_csv(OUT/'security_statistics.csv',index=False,encoding='utf-8-sig')
rec.to_csv(OUT/'recovery_results.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(hist).to_csv(OUT/'histogram_counts.csv',index=False,encoding='utf-8-sig')
elaine=stats[(stats.Image=='elaine')&(stats.Size==256)&(stats.K==2)&(stats.N==4)]
elaine.to_csv(OUT/'elaine_table6.csv',index=False,encoding='utf-8-sig')
# Distinct fixed-byte transforms: exhaustive enumeration of the 256 control bytes.
basis=np.array([1,2,4,8,16,32,64,128],dtype=np.uint8)
perms=len({grp_permutation(basis,key).tobytes() for key in range(256)})
rows=[]
for size,(k,n) in itertools.product(SIZES,THRESHOLDS):
    rows.append(dict(Size=size,K=k,N=n,NominalPreprocessingKeys=65536,DistinctPreprocessingMaps=perms*256,PaperEq38Log2=16+(k-1)*math.log2(size*size),IndependentCoefficientLog2=(k-1)*size*size*math.log2(257),FixedSeed=SEED))
pd.DataFrame(rows).to_csv(OUT/'keyspace_analysis.csv',index=False,encoding='utf-8-sig')
summary=stats.assign(StageGroup=stats.Stage.str.replace(r'^Share\d+$','Share',regex=True)).groupby(['Size','K','N','StageGroup']).agg(MeanEntropy=('Entropy','mean'),MeanAbsHorizontal=('Horizontal',lambda x:x.abs().mean()),MeanAbsVertical=('Vertical',lambda x:x.abs().mean()),MeanAbsDiagonal=('Diagonal',lambda x:x.abs().mean()),Records=('Entropy','size')).reset_index()
summary.to_csv(OUT/'security_summary.csv',index=False,encoding='utf-8-sig')
print('\nElaine 256x256 (2,4) comparison:'); print(elaine[['Stage','Entropy','Horizontal','Vertical','Diagonal','Count256']].to_string(index=False))
print('\nDistinct GRP permutations:',perms,'; distinct GRP+XOR maps:',perms*256)
print('Max absolute entropy difference:',rec.EntropyDelta.abs().max())
print('Exact recovery:',int(rec.Exact.sum()),'/',len(rec))
print('Statistics records:',len(stats),' / 540')
print('R11-B completed:',OUT)
assert len(rec)==54 and len(stats)==540 and rec.Exact.all()
