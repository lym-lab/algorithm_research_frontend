"""R9: fixed alpha and matched embedding SNR comparisons. Run from PyCharm."""
from pathlib import Path
import sys
from io import BytesIO
import tempfile
import subprocess
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image
from scipy.signal import butter, sosfiltfilt, resample_poly
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.embedding import embed_watermark as embed_high
from src.extraction import extract_watermark as extract_high
from src.embedding_lowband import embed_watermark as embed_low
from src.extraction_lowband import extract_watermark as extract_low

# 首次运行用6段语音，验证后改为 False，正式运行20段。
PILOT = True
SR = 44100
ALPHAS = [0.25, 1.0]
ATTACKS = ['None', 'LP4000', 'LP8000', 'LP12000', 'LP16000', 'MP3128', 'MP3320', 'RS16000']
AUDIO = ROOT / 'data/audio/sqam_processed/10s_raw'
OUT = ROOT / 'results' / ('sqam_lowband_pilot' if PILOT else 'sqam_lowband')
OUT.mkdir(parents=True, exist_ok=True)
WM = np.asarray(Image.open(ROOT / 'data/watermarks/cameraman_64.png').convert('L'), dtype=np.uint8)
assert WM.shape == (64, 64)
KW = dict(k=2, n=4, key1=173, key2=91, seed=42, wavelet='haar')


def snr(x, y):
    e = np.sum((x-y)**2)
    return float(10*np.log10(np.sum(x*x)/e)) if e else float('inf')


def pcm(x):
    buf = BytesIO()
    sf.write(buf, x, SR, format='WAV', subtype='PCM_16')
    buf.seek(0)
    return sf.read(buf, dtype='float64')[0]


def clipped(x):
    return int(np.count_nonzero((x < -1) | (x > 32767/32768)))


def attack(x, name):
    if name == 'None':
        return x.copy()
    if name.startswith('LP'):
        return sosfiltfilt(butter(6, int(name[2:]), fs=SR, output='sos'), x)
    if name == 'RS16000':
        return resample_poly(resample_poly(x, 160, 441), 441, 160)[:len(x)]
    if name.startswith('MP3'):
        with tempfile.TemporaryDirectory() as d:
            a,b,c = [Path(d)/f for f in ('input.wav','encoded.mp3','decoded.wav')]
            sf.write(a,x,SR,subtype='PCM_16')
            exe=imageio_ffmpeg.get_ffmpeg_exe()
            for args in [['-i',str(a),'-c:a','libmp3lame','-b:a',name[3:]+'k',str(b)],
                         ['-i',str(b),'-ac','1','-ar',str(SR),'-c:a','pcm_f32le',str(c)]]:
                subprocess.run([exe,'-nostdin','-v','error','-y',*args],check=True,capture_output=True)
            y,sr=sf.read(c,dtype='float64')
            if sr!=SR: raise ValueError('采样率不一致')
            return y
    raise ValueError(name)


def metrics(recovered):
    a,b=WM.ravel(),np.asarray(recovered,dtype=np.uint8).ravel()
    af,bf=a.astype(float),b.astype(float)
    denom=np.linalg.norm(af)*np.linalg.norm(bf)
    return dict(BER=float(np.unpackbits(np.bitwise_xor(a,b)).mean()),
                NC=float(af@bf/denom) if denom else np.nan,
                ExactRecovery=bool(np.array_equal(a,b)))


def matched_alpha(x, low1, low2, target):
    # 未量化嵌入波形对于 alpha 为仿射函数；求等误差能量的正根。
    v=low2-low1
    u=low1-v-x
    A=float(v@v); B=float(2*(u@v)); C=float(u@u)
    goal=float(np.sum((target-x)**2))
    if A<=1e-20: return [], float('nan')
    minimum=C+B*max(0.,-B/(2*A))+A*max(0.,-B/(2*A))**2
    disc=B*B-4*A*(C-goal)
    if disc<0: return [], minimum
    roots=sorted({r for r in ((-B-np.sqrt(disc))/(2*A),(-B+np.sqrt(disc))/(2*A)) if r>1e-8})
    return roots, minimum


def evaluate_case(x, marked, meta, extractor, base, records):
    cp=clipped(marked); carrier=pcm(marked)
    for name in ATTACKS:
        row=dict(**base, Attack=name, SNR=snr(x,carrier), ClippedSamples=cp)
        try:
            y=attack(carrier,name)
            if len(y)!=len(x): raise ValueError(f'长度不一致: {len(y)} vs {len(x)}')
            recovered,details=extractor(y,meta,selected_indices=[1,2],return_details=True)
            row.update(metrics(recovered),InvalidPixels=details['invalid_pixel_count'],Status='Completed')
            if name=='None' and not row['ExactRecovery']:
                print('注意：无攻击恢复失败',base,flush=True)
            if base['Audio']=='s49.wav' and name in ['None','LP8000','MP3128']:
                Image.fromarray(recovered.astype(np.uint8)).save(OUT/f"{base['Comparison']}_{base['Method']}_{base['ReferenceAlpha']}_{name}.png")
        except Exception as exc:
            row.update(Status='Error',Error=str(exc))
        records.append(row)


def main():
    tracks=sorted(AUDIO.glob('*.wav'))
    expected={f's{i}.wav' for i in [12,19,34,42,44,47,48,49,50,51,52,53,54,55,58,59,64,66,69,70]}
    if PILOT: expected={f's{i}.wav' for i in range(49,55)}
    tracks=[p for p in tracks if p.name in expected]
    assert {p.name for p in tracks}==expected, '缺少预处理音频'
    records=[]; matches=[]
    print('R9 固定Alpha计划记录:',len(tracks)*len(ALPHAS)*2*len(ATTACKS),flush=True)
    for i,p in enumerate(tracks,1):
        x,sr=sf.read(p,dtype='float64')
        assert sr==SR and x.shape==(441000,)
        low1,lm1=embed_low(x,WM,alpha=1.,**KW)
        low2,_=embed_low(x,WM,alpha=2.,**KW)
        for alpha in ALPHAS:
            print(f'[{i}/{len(tracks)}] {p.name} alpha={alpha}',flush=True)
            h,hm=embed_high(x,WM,alpha=alpha,**KW)
            l,lm=(low1,lm1) if alpha==1 else embed_low(x,WM,alpha=alpha,**KW)
            base=dict(Audio=p.name,ReferenceAlpha=alpha)
            for method,marked,meta,extractor in [('DD',h,hm,extract_high),('AA',l,lm,extract_low)]:
                evaluate_case(x,marked,meta,extractor,dict(**base,Comparison='FixedAlpha',Method=method,Alpha=alpha),records)
            roots,minimum=matched_alpha(x,low1,low2,h)
            target_snr=snr(x,pcm(h))
            candidates=[]
            for r in roots:
                m,mm=embed_low(x,WM,alpha=r,**KW)
                diff=abs(snr(x,pcm(m))-target_snr)
                if clipped(m)==0 and clipped(h)==0 and diff<=0.25:
                    candidates.append((diff,r,m,mm))
            match=dict(**base,TargetSNR=target_snr,MinLowbandErrorEnergy=minimum,PositiveRoots=len(roots))
            if candidates:
                diff,r,m,mm=min(candidates,key=lambda c:(c[0],c[1]))
                match.update(Status='Matched',LowAlpha=r,SNRDifference=diff,LowSNR=snr(x,pcm(m)))
                # 基准已测过，复制相同攻击条件的基准记录，不重复计作独立实验。
                previous=[dict(t,Comparison='MatchedSNR',ReusedBaseline=True) for t in records if t['Comparison']=='FixedAlpha' and t['Method']=='DD' and t['Audio']==p.name and t['ReferenceAlpha']==alpha]
                records.extend(previous)
                evaluate_case(x,m,mm,extract_low,dict(**base,Comparison='MatchedSNR',Method='AA',Alpha=r,ReusedBaseline=False),records)
            else:
                match.update(Status='NoMatch',Reason='无正根或PCM16 SNR差超过0.25dB或存在削波')
            matches.append(match)
        pd.DataFrame(records).to_csv(OUT/'results.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(matches).to_csv(OUT/'snr_matching.csv',index=False,encoding='utf-8-sig')
    df=pd.DataFrame(records); valid=df[df.Status=='Completed']
    summary=valid.groupby(['Comparison','ReferenceAlpha','Method','Attack']).agg(MeanSNR=('SNR','mean'),MeanBER=('BER','mean'),MeanNC=('NC','mean'),ExactRate=('ExactRecovery','mean'),Cases=('Audio','count')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    for comp in summary.Comparison.unique():
        for alpha in ALPHAS:
            part=summary[(summary.Comparison==comp)&(summary.ReferenceAlpha==alpha)]
            if part.empty: continue
            fig,ax=plt.subplots(figsize=(11,5))
            for method in ['DD','AA']:
                v=part[part.Method==method].set_index('Attack').reindex(ATTACKS)
                ax.plot(ATTACKS,v.MeanBER,marker='o',label=method)
            ax.set(ylabel='Mean BER',title=f'{comp}, reference alpha={alpha}',ylim=(0,1))
            ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(OUT/f'{comp}_{alpha}_BER.png',dpi=200); plt.close(fig)
    print(summary.to_string(index=False))
    print('匹配情况:',pd.DataFrame(matches).Status.value_counts().to_dict())
    print('固定Alpha记录:',int((df.Comparison=='FixedAlpha').sum()))
    print('异常记录:',int((df.Status!='Completed').sum()))
    print('输出目录:',OUT)

if __name__=='__main__': main()
