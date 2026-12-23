"""R11-D: independent Table 4/5 comparison; unspecified settings are assumptions."""
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
import sys, subprocess, json, traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, resample_poly
from PIL import Image
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr

PILOT = False
SR = 44100
ALPHAS = [0.25, 1.0]
THRESHOLDS = [(2,4), (4,8)]
ATTACKS = ['Closed-loop','GN-20','GN-30','MP3-64','MP3-128','MP4-96','LF-8k','LF-12k','RS','EA','DAAD']
PAPER_BER = [0,0,0,0,0,0,0.7550,0.7550,0.1256,0,0]
PAPER_NC = [1,1,1,1,1,1,0.8766,0.8766,0.5674,1,1]
OUT = ROOT/'results'/('paper_robustness_pilot' if PILOT else 'paper_robustness_experiment')
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def pcm(x):
    b = BytesIO()
    sf.write(b,x,SR,format='WAV',subtype='PCM_16')
    b.seek(0)
    y, sr = sf.read(b,dtype='float64')
    assert sr == SR
    return y


def fit(x, n):
    return np.pad(x,(0,max(0,n-len(x))))[:n]


def noise(x, db, seed):
    z = np.random.default_rng(seed).standard_normal(len(x))
    return z * np.linalg.norm(x) / (np.linalg.norm(z)*10**(db/20))


def codec(x, attack, tmp):
    source = tmp/'input.wav'
    encoded = tmp/('encoded.mp4' if attack=='MP4-96' else 'encoded.mp3')
    decoded = tmp/'decoded.wav'
    sf.write(source,x,SR,subtype='PCM_16')
    codec_args = ['-c:a','aac','-profile:a','aac_low','-b:a','96k'] if attack=='MP4-96' else ['-c:a','libmp3lame','-b:a',attack.split('-')[-1]+'k']
    for args in [['-i',str(source),*codec_args,str(encoded)],['-i',str(encoded),'-ac','1','-ar',str(SR),'-c:a','pcm_s16le',str(decoded)]]:
        subprocess.run([FFMPEG,'-hide_banner','-loglevel','error','-y',*args],check=True,capture_output=True,text=True)
    y,sr = sf.read(decoded,dtype='float64')
    assert sr==SR and y.ndim==1
    return y


def attack_audio(x, attack, seed, tmp):
    if attack=='Closed-loop': return x.copy()
    if attack.startswith('GN-'): return x+noise(x,int(attack.split('-')[-1]),seed)
    if attack.startswith(('MP3-','MP4-')): return codec(x,attack,tmp)
    if attack.startswith('LF-'):
        cutoff=int(attack.split('-')[-1][:-1])*1000
        return sosfiltfilt(butter(6,cutoff,fs=SR,output='sos'),x)
    if attack=='RS': return resample_poly(resample_poly(x,1,2),2,1)
    if attack=='EA':
        delay=int(.1*SR)
        y=x.copy(); y[delay:]+=.4*x[:-delay]
        return y
    if attack=='DAAD':
        # Explicit local assumption, not author parameters:
        # 30 dB Gaussian noise, compress noise amplitude by 0.8,
        # then speed up entire mixture 5% (pitch changes too).
        return resample_poly(x+.8*noise(x,30,seed),20,21)
    raise ValueError(attack)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ROOT/'results/sqam_dataset/dataset_manifest.csv')
    manifest=manifest[manifest.Status=='Completed'].copy()
    assert len(manifest)==20 and manifest.Audio.nunique()==20
    if PILOT: manifest=manifest[manifest.Audio.isin(['s49.wav','s59.wav','s64.wav'])]
    assert len(manifest)==(3 if PILOT else 20)
    w=np.array(Image.open(ROOT/'data/watermarks/cameraman_64.png').convert('L'),dtype=np.uint8)
    assert w.shape==(64,64)
    planned=len(manifest)*len(ALPHAS)*len(THRESHOLDS)*len(ATTACKS)
    settings=dict(sample_rate=SR,alphas=ALPHAS,thresholds=THRESHOLDS,attacks=ATTACKS,pilot=PILOT,ffmpeg=FFMPEG,ffmpeg_version=subprocess.check_output([FFMPEG,'-version'],text=True).splitlines()[0],noise='Exact energy SNR relative to marked PCM16; seed 1000+SQAM track index, same noise direction across configurations',lowpass='6th order Butterworth, zero-phase sosfiltfilt, separate 8 and 12 kHz',mp4='AAC-LC 96 kbps MP4 container; approximation',echo='100 ms, 0.4 decay, truncated tail',daad='Local approximation: Gaussian noise 30 dB, noise amplitude multiplied by 0.8, entire mixture sped up 1.05x by polyphase resampling',alignment='truncate or zero-pad to original length; no active synchronization',baseline='PCM16; all non-codec attacks PCM16 roundtrip',paper_table5='BER units unclear; LF paper row shared by both cutoff comparisons, not two separate reported measurements')
    (OUT/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    rows=[]; errors=[]; i=0
    print(f'R11-D planned: {planned}; PILOT={PILOT}',flush=True)
    with TemporaryDirectory() as folder:
        tmp=Path(folder)
        for item in manifest.itertuples(index=False):
            x,sr=sf.read(ROOT/'data/audio/sqam_processed/10s_raw'/item.Audio,dtype='float64')
            assert sr==SR and x.shape==(441000,) and np.isfinite(x).all()
            seed=1000+int(Path(item.Audio).stem.lstrip('s'))
            for k,n in THRESHOLDS:
                for a in ALPHAS:
                    base=dict(Audio=item.Audio,Category=item.Category,K=k,N=n,Alpha=a,NoiseSeed=seed)
                    try:
                        y,m=embed_watermark(x,w,alpha=a,k=k,n=n,key1=173,key2=91,seed=42)
                        path=tmp/'meta.npz'; save_metadata(path,m); m=load_metadata(path)
                        baseline=pcm(y)
                        baseline_clips=int(np.count_nonzero((y < -1)|(y > 32767/32768)))
                    except Exception as e:
                        for name in ATTACKS:
                            i+=1; errors.append(dict(**base,Attack=name,Stage='embed',Error=repr(e),Traceback=traceback.format_exc()))
                        print('EMBED ERROR',base,e,flush=True); continue
                    for name in ATTACKS:
                        i+=1
                        try:
                            raw=attack_audio(baseline,name,seed,tmp)
                            lengthdiff=len(raw)-len(x)
                            z=fit(raw,len(x))
                            clips=int(np.count_nonzero((z < -1)|(z > 32767/32768)))
                            if name!='Closed-loop' and not name.startswith(('MP3-','MP4-')): z=pcm(z)
                            r,d=extract_watermark(z,m,selected_indices=list(range(1,k+1)),return_details=True)
                            row=dict(**base,Attack=name,**evaluate(x,z,w,r,SR),ExactRecovery=bool(np.array_equal(w,r)),InvalidPixels=int(d['invalid_pixel_count']),BaselineSNR=snr(x,baseline),AttackSNR=snr(baseline,z),BaselinePotentialClips=baseline_clips,AttackPotentialClips=clips,LengthDifference=lengthdiff)
                            rows.append(row)
                            print(f'[{i}/{planned}] {item.Audio} ({k},{n}) a={a} {name} BER={row["BER"]:.8f} NC={row["NC"]:.6f} Exact={row["ExactRecovery"]} delta={lengthdiff}',flush=True)
                        except Exception as e:
                            errors.append(dict(**base,Attack=name,Stage='attack/extract',Error=repr(e),Traceback=traceback.format_exc()))
                            print(f'[{i}/{planned}] ERROR {name}: {e}',flush=True)
                    pd.DataFrame(rows).to_csv(OUT/'robustness_results.csv',index=False,encoding='utf-8-sig')
                    pd.DataFrame(errors,columns=['Audio','Category','K','N','Alpha','NoiseSeed','Attack','Stage','Error','Traceback']).to_csv(OUT/'errors.csv',index=False,encoding='utf-8-sig')
    df=pd.DataFrame(rows)
    if df.empty: raise RuntimeError('No successful cases')
    summary=df.groupby(['K','N','Alpha','Attack'],as_index=False).agg(MeanBER=('BER','mean'),MeanNC=('NC','mean'),ExactRate=('ExactRecovery','mean'),MeanBaselineSNR=('BaselineSNR','mean'),Cases=('Audio','count'),ClippedCases=('AttackPotentialClips',lambda s:int((s>0).sum())))
    summary.to_csv(OUT/'attack_summary.csv',index=False,encoding='utf-8-sig')
    paper=pd.DataFrame(dict(Attack=ATTACKS,PaperBER=PAPER_BER,PaperNC=PAPER_NC))
    paper['Note']='Paper BER units unclear; reference only'
    paper.loc[paper.Attack.str.startswith('LF-'),'Note']='Same single paper LF row; cutoff details unclear'
    paper.loc[paper.Attack.isin(['MP4-96','DAAD']),'Note']='Local approximation; paper parameters incomplete'
    summary.merge(paper,on='Attack',how='left').to_csv(OUT/'paper_comparison.csv',index=False,encoding='utf-8-sig')
    df.groupby(['Category','K','N','Alpha','Attack'],as_index=False).agg(MeanBER=('BER','mean'),MeanNC=('NC','mean'),ExactRate=('ExactRecovery','mean'),Cases=('Audio','count')).to_csv(OUT/'category_summary.csv',index=False,encoding='utf-8-sig')
    for metric in ['MeanBER','MeanNC','ExactRate']:
        table=summary.pivot(index=['K','N','Alpha'],columns='Attack',values=metric).reindex(columns=ATTACKS)
        fig,ax=plt.subplots(figsize=(13,4)); im=ax.imshow(table.values,aspect='auto',vmin=0,vmax=1,cmap='viridis_r' if metric=='MeanBER' else 'viridis')
        ax.set_xticks(range(len(ATTACKS)),ATTACKS,rotation=35,ha='right'); ax.set_yticks(range(len(table)),[f'({k},{n}) a={a:g}' for k,n,a in table.index]); ax.set_title(metric+' — independent paper comparison')
        for j in range(len(table)):
            for h in range(len(ATTACKS)):
                v=table.values[j,h]; ax.text(h,j,f'{v:.3f}',ha='center',va='center',color='white' if (v>.55 if metric=='MeanBER' else v<.55) else 'black',fontsize=8)
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(OUT/f'{metric}_heatmap.png',dpi=200); plt.close(fig)
    print(summary.to_string(index=False))
    control=df[df.Attack=='Closed-loop']; attacked=df[df.Attack!='Closed-loop']
    print(f'Planned: {planned}; Completed: {len(df)}; Errors: {len(errors)}')
    print(f'Closed-loop exact: {control.ExactRecovery.sum()}/{len(control)}')
    print(f'Attacked exact: {attacked.ExactRecovery.sum()}/{len(attacked)}')
    print('Output:',OUT)
    if errors or len(df)!=planned: raise RuntimeError('Incomplete experiment; inspect errors.csv')

if __name__=='__main__': main()
