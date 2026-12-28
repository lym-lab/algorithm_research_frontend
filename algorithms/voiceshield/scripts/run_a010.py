"""Single LibriTTS example, CPU. Use upstream protection routine without training or evaluation models."""
import json, argparse, time, math, os
from pathlib import Path

# Keep librosa/Numba cache probes out of a read-only Python installation.
os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(__file__).resolve().parents[1]/'results/A010/numba_cache'))
import torch, soundfile as sf
from a010_generator import ROOT, load


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=1)
    ap.add_argument('--sample',default='single')
    args=ap.parse_args()
    if args.steps<1: ap.error('Positive step count required')
    if args.sample not in ('single','long') and args.steps!=1: ap.error('New samples require one step')
    from a010_sample import manifest, checked_feature
    source=manifest(args.sample)
    checked_feature(source.read_text('utf8').strip())
    hp,net=load()
    import protect
    ds=protect.TextAudioSpeakerLoader(str(source),hp.data)
    assert len(ds)==1
    batch=protect.TextAudioSpeakerCollate()([ds[0]])
    audio=batch[4].detach().clone()
    eps=8/255
    start=time.perf_counter()
    losses,noise=protect.perturb(hp,net,batch,eps,eps/10,args.steps,[.05,10],'SafeSpeech','cpu')
    elapsed=time.perf_counter()-start
    assert all(math.isfinite(float(v)) for v in losses.values())
    assert noise.shape==audio.shape and torch.isfinite(noise).all() and 0<noise.abs().max()<=eps+1e-7
    output=(audio+noise).clamp(-1,1)[0,0].detach().numpy()
    dest=ROOT/'results/A010'/str(time.time_ns())
    dest.mkdir(parents=True)
    sf.write(dest/'protected.wav',output,hp.data.sampling_rate,subtype='PCM_16')
    saved,sr=sf.read(dest/'protected.wav',dtype='float32')
    assert sr==hp.data.sampling_rate and len(saved)==audio.shape[-1]
    delta=torch.from_numpy(saved)-audio[0,0]
    assert 0<delta.abs().max()<=eps+1/32768+1e-7
    info=dict(source=source.read_text('utf8').split('|')[0],steps=args.steps,device='cpu',mode='SafeSpeech',elapsed=elapsed,losses=losses,rate=sr,frames=len(saved),peak_change=float(delta.abs().max()),snr_db=float(10*torch.log10(audio.square().sum()/delta.square().sum())))
    import hashlib, platform
    audio_path=Path(info['source'])
    info['reproduction'] = dict(
        python=platform.python_version(), torch=str(torch.__version__),
        threads=torch.get_num_threads(), seed=int(hp.train.seed),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        epsilon=eps, step_size=eps/10,
        input_sha256=hashlib.sha256(audio_path.read_bytes()).hexdigest(),
        feature_sha256=hashlib.sha256(audio_path.with_suffix('.bert.pt').read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256((dest/'protected.wav').read_bytes()).hexdigest())
    text=json.dumps(info,indent=2,allow_nan=False)
    (dest/'report.json').write_text(text,encoding='utf8')
    print(dest.relative_to(ROOT),text)
    print('RUN_ID='+dest.name)

if __name__=='__main__': main()
