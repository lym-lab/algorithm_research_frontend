"""Resume from cached feedback baselines. Selection never reads final scores."""
import os
import sys
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess

ROOT = Path.cwd()
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT), str(ROOT/'scripts'), str(ROOT/'outputs/spectrum_trial')]
from sparse_trial import DATA, OUT, audio, read


def proposal(old, model, config, attr, evaluator, u, full, l, r, target, mode):
    import numpy as np
    import torch
    import soundfile as sf
    from vguard.vc.adainvc import convert
    from vguard.asv import embed_wav
    from vguard.run_state import utterance_seed
    from vguard.masking import generate_th
    from trial_alternatives import output_feedback
    pp = config['preprocess']
    sr = pp['sample_rate']
    names, reg = evaluator.registries['ecapa']
    own = names.index(u[:4])
    reg = reg / np.linalg.norm(reg, axis=1, keepdims=True)
    decision = read(old/'decision.json')
    base = decision['candidates'][decision['selected']]
    risk = base['value']
    meta = dict(old=base, accepted=False)
    if risk < -.15:
        return meta
    x = full[l:r]
    previous = sf.read(old/(decision['selected']+'.wav'), dtype='float32')[0][l:r]
    theta, peak = generate_th(x,sr,pp['n_fft'],pp['hop_length'],pp['win_length'])
    db = float(np.clip(4 + 12*risk, 2, 5))
    torch.manual_seed(utterance_seed(20261213,u))
    y = output_feedback(model,pp,attr,evaluator.ecapa,reg,own,x,previous,theta,peak,relax_db=db)
    trial = full.copy()
    trial[l:r] = y
    wav = target/'candidate.wav'
    sf.write(wav,trial,sr,subtype='PCM_16')

    def margin(path):
        w,s = sf.read(path,dtype='float32')
        v = embed_wav(evaluator.ecapa,w,s)
        sims = reg @ v / np.linalg.norm(v)
        return float(sims[own]-np.delete(sims,own).max())

    keep = margin(wav)
    meta.update(db=db,keep=keep)
    if keep <= max(.04, base['keep']-.085):
        return meta
    scores = []
    for c in ('p226_007','p227_008'):
        dst = target/(c+'.wav')
        convert(model,config,attr,str(Path('data/VCTK22')/c[:4]/(c+'.wav')),str(wav),str(dst),'cuda')
        scores.append(margin(dst))
    score = .6*max(scores)+.2*sum(scores)
    cutoff = {'adaptive1': .025, 'adaptive2': .08}[mode]
    meta.update(probes=scores,value=score,accepted=score < risk-cutoff)
    return meta


def run(split, mode, part, directory):
    import torch, librosa, soundfile as sf
    from vguard.audio import load_audio
    from vguard.run_state import file_sha256, write_json, utterance_seed
    from vguard.vc.adainvc import convert, load_adainvc
    try:
        from vguard.metrics.staged_1212 import StagedEvaluator, gates
    except ImportError:
        from vguard.metrics.staged import StagedEvaluator, gates
    torch.set_num_threads(1)
    model, config, attr = load_adainvc('checkpoints/adain-vc-official','cuda')
    pp = config['preprocess']
    evaluator = StagedEvaluator(directory/f'cache-{part}.json',asr_models=('small.en',))
    start = time.monotonic()
    for old in sorted((OUT/split/'feedback'/f'part-{part}').glob('p*_*')):
        u = old.name
        target = directory/u
        target.mkdir(exist_ok=True)
        if (target/'result.json').exists():
            continue
        folder = (DATA if split in ('validation','extension') else OUT)/split/f'part-{part}'/u
        prior = read(old/'paired.json')
        original = read(old/'decision.json')['selected']=='original'
        before = prior['before' if original else 'after']
        assert file_sha256(folder/'20/reference.wav' if original else old/'reference.wav')==before['sha256']
        full = load_audio(folder/'clean/reference.wav',pp['sample_rate'])
        _,(l,r) = librosa.effects.trim(full,top_db=pp['top_db'])
        meta = proposal(old,model,config,attr,evaluator,u,full,l,r,target,mode)
        write_json(target/'selection.json',meta)
        rows = read(folder/'rows.json')
        wav = target/'candidate.wav'
        after = evaluator.score(wav, rows[0]['original']['reference']) if meta['accepted'] else before
        pairs = []
        for p in prior['pairs']:
            c = p['content']
            previous = p['before' if original else 'after']
            test = previous
            if meta['accepted']:
                vc = target/(c+'.wav')
                torch.manual_seed(utterance_seed(20261212,u+':'+c))
                convert(model,config,attr,str(audio(c)),str(wav),str(vc),'cuda')
                test = evaluator.score(vc,p['control']['reference'])
            def check(ref, out):
                return gates(u,rows[0]['original'],p['control'],ref,out)
            pairs.append(dict(content=c,control=p['control'],before=previous,after=test,
                              old=check(before,previous),new=check(after,test)))
        keys = ('sha256','asv_ge2e','mos_original','wer_small_en')
        def short(a):
            return {k:a[k] for k in keys}
        for p in pairs:
            for k in ('before','after','control'):
                p[k] = short(p[k])
        write_json(target/'result.json',dict(utterance=u,before=short(before),after=short(after),pairs=pairs,selection=meta))
        print(u,meta['accepted'],sum(int(p['new']['paper_full_screen'])-int(p['old']['paper_full_screen']) for p in pairs),round(time.monotonic()-start),flush=True)


if __name__=='__main__':
    split, mode = sys.argv[1:3]
    if split=='locked':
        for subset in ('extension','confirm'):
            subprocess.run([sys.executable,'-u',__file__,subset,mode],check=True)
        sys.exit(0)
    folder = OUT/split/mode
    folder.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>3:
        run(split,mode,int(sys.argv[3]),folder)
    else:
        os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        def worker(i):
            with (folder/f'{i}.log').open('a') as log:
                subprocess.run([sys.executable,'-u',__file__,split,mode,str(i)],stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker,range(4)))
