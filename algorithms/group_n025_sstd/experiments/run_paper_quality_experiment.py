"""R11-C1: fixed payload/duration paper-parameter comparison, not a Table 2 replication."""
from pathlib import Path
import sys
from io import BytesIO
from tempfile import TemporaryDirectory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr

PILOT = False
SR = 44100
ALPHAS = [0.5, 1, 1.5, 2, 2.5, 3]
NAMES = ['airplane','baboon','barbara','boat','cameraman','elaine','lena','man','peppers']
K,N = 4,8
PAPER_SNR = [34.17513,30.20178,26.51670,22.57891,19.01782,18.85019]
PAPER_CAP = [57.03,3281.25,4582.0,5690.1,6574.32,7241.44]
OUT = ROOT/'results'/('paper_quality_pilot' if PILOT else 'paper_quality_experiment')

def roundtrip(x, subtype):
    b = BytesIO()
    sf.write(b,x,SR,format='WAV',subtype=subtype)
    b.seek(0)
    y,sr = sf.read(b,dtype='float64')
    assert sr == SR and y.shape == x.shape
    return y

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = pd.read_csv(ROOT/'results/sqam_dataset/dataset_manifest.csv')
    manifest = manifest[manifest.Status=='Completed']
    assert len(manifest)==20
    if PILOT:
        manifest=manifest[manifest.Audio.isin(['s49.wav','s59.wav','s64.wav'])]
        assert len(manifest)==3
    names=['cameraman'] if PILOT else NAMES
    images={name:np.asarray(Image.open(ROOT/'data/watermarks'/f'{name}_64.png').convert('L'),dtype=np.uint8) for name in names}
    assert all(w.shape==(64,64) for w in images.values())
    total=len(manifest)*len(names)*len(ALPHAS)
    records=[]
    print(f'R11-C1: {total} planned configurations; PILOT={PILOT}',flush=True)
    with TemporaryDirectory() as tmp:
        for item in manifest.itertuples(index=False):
            x,sr=sf.read(ROOT/'data/audio/sqam_processed/10s_raw'/item.Audio,dtype='float64')
            assert sr==SR and x.shape==(441000,) and np.isfinite(x).all()
            for name,w in images.items():
                for a in ALPHAS:
                    rec=dict(Audio=item.Audio,Category=item.Category,Watermark=name,Alpha=a,K=K,N=N,Duration=len(x)/SR,InputRMS=float(np.sqrt(np.mean(x*x))),InputPeak=float(np.max(np.abs(x))))
                    try:
                        y,meta=embed_watermark(x,w,alpha=a,k=K,n=N,key1=173,key2=91,seed=42)
                        path=Path(tmp)/'meta.npz'
                        save_metadata(path,meta)
                        meta=load_metadata(path)
                        pcm=roundtrip(y,'PCM_16')
                        f=roundtrip(y,'FLOAT')
                        clips=int(np.count_nonzero((y < -1)|(y > 32767/32768)))
                        rec.update(PotentialClippedSamples=clips,MarkedPeak=float(np.max(np.abs(y))),MetadataBytes=path.stat().st_size,FloatSNR=snr(x,f))
                        for label,z in [('PCM',pcm),('Float',f)]:
                            r,details=extract_watermark(z,meta,selected_indices=list(range(1,K+1)),return_details=True)
                            m=evaluate(x,z,w,r,SR)
                            rec.update({label+key:val for key,val in m.items()})
                            rec[label+'Exact']=bool(np.array_equal(w,r))
                            rec[label+'Invalid']=int(details['invalid_pixel_count'])
                        rec['QualityPass']=rec['PCMSNR']>=20 and rec['PCMExact'] and clips==0
                        rec['Status']='Completed'
                        print(f'[{len(records)+1}/{total}] {item.Audio} {name} a={a} SNR={rec["PCMSNR"]:.3f} BER={rec["PCMBER"]:.8f} FloatBER={rec["FloatBER"]:.8f} clip={clips}',flush=True)
                    except Exception as e:
                        rec.update(Status='Error',ErrorMessage=repr(e))
                        print('ERROR',rec,flush=True)
                    records.append(rec)
                pd.DataFrame(records).to_csv(OUT/'quality_results.csv',index=False,encoding='utf-8-sig')
    df=pd.DataFrame(records)
    df[df.Status=='Error'].to_csv(OUT/'errors.csv',index=False)
    v=df[df.Status=='Completed'].copy()
    if v.empty: raise RuntimeError('No completed cases')
    s=v.groupby('Alpha',as_index=False).agg(MeanSNR=('PCMSNR','mean'),StdSNR=('PCMSNR','std'),MeanFloatSNR=('FloatSNR','mean'),MeanBER=('PCMBER','mean'),MeanFloatBER=('FloatBER','mean'),ExactRate=('PCMExact','mean'),FloatExactRate=('FloatExact','mean'),QualityRate=('QualityPass','mean'),MeanCapacity=('PCMCapacity','mean'),ClippedCases=('PotentialClippedSamples',lambda x:int((x>0).sum())),Cases=('Audio','count'))
    s=s.merge(pd.DataFrame({'Alpha':ALPHAS,'PaperSNR':PAPER_SNR,'PaperCapacity':PAPER_CAP}),on='Alpha',how='left')
    s['SNRDifference']=s.MeanSNR-s.PaperSNR
    s.to_csv(OUT/'quality_summary.csv',index=False,encoding='utf-8-sig')
    v.groupby(['Alpha','Category'],as_index=False).agg(MeanSNR=('PCMSNR','mean'),MeanBER=('PCMBER','mean'),ExactRate=('PCMExact','mean'),Cases=('Audio','count')).to_csv(OUT/'category_summary.csv',index=False,encoding='utf-8-sig')
    for filename,cols,ylabel in [('snr_comparison.png',['MeanSNR','MeanFloatSNR','PaperSNR'],'SNR (dB)'),('ber_comparison.png',['MeanBER','MeanFloatBER'],'Mean BER'),('recovery_comparison.png',['ExactRate','FloatExactRate','QualityRate'],'Rate'),('capacity_comparison.png',['MeanCapacity','PaperCapacity'],'Nominal capacity (bps)')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for c in cols: ax.plot(s.Alpha,s[c],marker='o',label=c)
        ax.set(xlabel='Alpha',ylabel=ylabel,title='R11-C1: fixed local payload; paper settings differ')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(OUT/filename,dpi=200); plt.close(fig)
    print('\n',s.to_string(index=False))
    print('Planned:',total,'Records:',len(df),'Completed:',len(v),'Errors:',len(df)-len(v))
    print('Output:',OUT)

if __name__=='__main__': main()
