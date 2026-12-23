from pathlib import Path
from io import BytesIO
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr
from src.transforms import decompose_audio, reconstruct_audio

SR = 44100
AUDIOS = ['s49.wav', 's59.wav', 's64.wav']
DURATIONS = [5, 10, 15]
THRESHOLDS = [(2, 4), (4, 8)]
ALPHAS = [0.0625, 0.25, 1.0]
INPUT = ROOT / 'data/audio/sqam_processed/full'
OUT = ROOT / 'results/paper_matrix_experiment'
OUT.mkdir(parents=True, exist_ok=True)
wm = np.asarray(Image.open(ROOT / 'data/watermarks/cameraman_64.png').convert('L'), dtype=np.uint8)
assert wm.shape == (64, 64)

def pcm16(x):
    b = BytesIO()
    sf.write(b, x, SR, format='WAV', subtype='PCM_16')
    b.seek(0)
    return sf.read(b, dtype='float64')[0]

def energy(x):
    return float(np.dot(x, x))

# Verify inputs before starting.
sources = {}
for name in AUDIOS:
    x, sr = sf.read(INPUT / name, dtype='float64')
    assert sr == SR and x.ndim == 1, name
    assert len(x) >= max(DURATIONS)*SR, name
    sources[name] = x

records, controls, segments, errors = [], [], [], []
planned = len(AUDIOS)*len(DURATIONS)*len(THRESHOLDS)*len(ALPHAS)
print('R11-C3 planned configurations:', planned)
i = 0
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / 'metadata.npz'
    for name, full in sources.items():
        for duration in DURATIONS:
            length = duration * SR
            start = (len(full)-length)//2
            x = full[start:start+length].copy()
            for k, n in THRESHOLDS:
                base = dict(Audio=name, Duration=duration, K=k, N=n)
                control_ready = False
                for alpha in ALPHAS:
                    i += 1
                    row = dict(**base, Alpha=alpha)
                    try:
                        y, meta = embed_watermark(x, wm, alpha=alpha, k=k, n=n, key1=173, key2=91, seed=42)
                        # Reuse original segment geometry; no algorithm modification.
                        if not control_ready:
                            flat = x.copy()
                            unchanged = x.copy()
                            segment_rows = []
                            for m in meta['segments']:
                                a, b = int(m['start']), int(m['end'])
                                u, r = int(m['used_length']), int(m['rows'])
                                d = decompose_audio(x[a:a+u], rows=r, wavelet=m['wavelet'])
                                s = d['S']
                                mean = float(np.mean(s))
                                flat[a:a+u] = reconstruct_audio(d, np.full_like(s, mean))
                                unchanged[a:a+u] = reconstruct_audio(d)
                                segment_rows.append(dict(**base, Share=int(m['share_index']), SegmentSamples=b-a, UsedSamples=u, TailSamples=b-a-u, MatrixRows=r, MatrixColumns=int(d['Vt'].shape[1]), SingularMean=mean, SingularStd=float(np.std(s)), SingularSpreadEnergy=energy(s-mean), SegmentFlatErrorEnergy=energy(flat[a:a+u]-x[a:a+u])))
                            controls.append(dict(**base, FlatSNR=snr(x, flat), FlatErrorEnergy=energy(flat-x), TransformMaxError=float(np.max(np.abs(unchanged-x)))))
                            segments.extend(segment_rows)
                            control_ready = True
                        clip = int(np.count_nonzero((y < -1) | (y > 32767/32768)))
                        z = pcm16(y)
                        save_metadata(path, meta)
                        recovered = extract_watermark(z, load_metadata(path), selected_indices=list(range(1,k+1)))
                        metrics = evaluate(x,z,wm,recovered,SR)
                        exact = bool(np.array_equal(wm,recovered))
                        # Exact decomposition of waveform distortion energy, before WAV storage.
                        e0, ew = flat-x, y-flat
                        cross = float(2*np.dot(e0,ew))
                        total = energy(y-x)
                        records.append(dict(**row, **metrics, ExactRecovery=exact, Clip=clip, QualityPass=bool(exact and clip==0 and metrics['SNR']>=20), FlatSNR=snr(x,flat), FlatEnergy=energy(e0), IncrementEnergy=energy(ew), CrossEnergy=cross, TotalErrorEnergy=total, EnergyIdentityResidual=abs(total-energy(e0)-energy(ew)-cross), MetadataBytes=path.stat().st_size))
                        print(f'[{i}/{planned}] {name} {duration}s ({k},{n}) a={alpha} SNR={metrics["SNR"]:.4f} BER={metrics["BER"]:.8f} FlatSNR={snr(x,flat):.4f} clip={clip}', flush=True)
                    except Exception as e:
                        errors.append(dict(**row, Error=repr(e)))
                        print(f'[{i}/{planned}] ERROR {row}: {e}', flush=True)
                pd.DataFrame(records).to_csv(OUT/'matrix_results.csv', index=False, encoding='utf-8-sig')

df = pd.DataFrame(records)
cf = pd.DataFrame(controls)
pd.DataFrame(segments).to_csv(OUT/'segment_geometry.csv',index=False,encoding='utf-8-sig')
cf.to_csv(OUT/'mean_only_controls.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(errors,columns=['Audio','Duration','K','N','Alpha','Error']).to_csv(OUT/'errors.csv',index=False,encoding='utf-8-sig')
if df.empty:
    raise RuntimeError('No successful records; see errors.csv')
summary = df.groupby(['Duration','K','N','Alpha'],as_index=False).agg(MeanSNR=('SNR','mean'),MeanBER=('BER','mean'),ExactRate=('ExactRecovery','mean'),QualityRate=('QualityPass','mean'),MeanFlatSNR=('FlatSNR','mean'),MeanCapacity=('Capacity','mean'),ClippedCases=('Clip',lambda x: int((x>0).sum())),Cases=('Audio','count'))
summary.to_csv(OUT/'matrix_summary.csv',index=False,encoding='utf-8-sig')
for n in [4,8]:
    fig, ax = plt.subplots(figsize=(8,5))
    for alpha in ALPHAS:
        g = summary[(summary.N==n)&(summary.Alpha==alpha)].sort_values('Duration')
        ax.plot(g.Duration,g.MeanSNR,'o-',label=f'Alpha={alpha}')
    g = cf[cf.N==n].groupby('Duration').FlatSNR.mean()
    ax.plot(g.index,g.values,'s--',label='Mean replacement only')
    ax.axhline(20,linestyle=':',label='20 dB reference')
    ax.set(xlabel='Duration (s)',ylabel='Mean SNR (dB)',title=f'Matrix and duration analysis: n={n}',xticks=DURATIONS)
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/f'snr_duration_n{n}.png',dpi=250); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5))
g=cf.groupby(['Duration','N']).FlatSNR.mean().unstack()
g.plot.bar(ax=ax); ax.set(ylabel='Mean SNR (dB)',title='Mean-only replacement control'); ax.grid(axis='y',alpha=.3); fig.tight_layout(); fig.savefig(OUT/'mean_only_snr.png',dpi=250); plt.close(fig)
print('\nMatrix summary:'); print(summary.to_string(index=False))
print('\nMean-only controls:'); print(cf.to_string(index=False))
print('Planned:',planned,'Completed:',len(df),'Errors:',len(errors))
print('Mean-only controls:',len(cf),'/ 18')
print('Segment geometry records:',len(segments),'/ 108')
print('Exact recovery:',int(df.ExactRecovery.sum()),'/',len(df))
print('Maximum transform roundtrip error:',cf.TransformMaxError.max())
print('Maximum energy identity residual:',df.EnergyIdentityResidual.max())
print('Output:',OUT)
