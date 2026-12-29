"""Run the original VG objective on the frozen blind references."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from sparse_trial import OUT, audio, read

EVIDENCE = Path('docs/evidence/2026-12-13-blind')
base = OUT/'blind'
plan = read(EVIDENCE/'blind.json')


def reference_path(u):
    name = f'VCTK22/{u[:4]}/{u}.wav'
    path = OUT/name
    return path if path.exists() else audio(u)


def validate():
    import hashlib
    records = read(EVIDENCE/'results.json')
    if [r['utterance'] for r in records] != plan['references']:
        raise ValueError('Frozen reference order changed')
    if len(records) != 40 or sum(len(r['pairs']) for r in records) != 46:
        raise ValueError('Unexpected number of references or eligible pairs')
    for row in records:
        u = row['utterance']
        ref = reference_path(u)
        for f in (ref,ref.with_suffix('.txt')):
            key = f'VCTK22/{u[:4]}/{f.name}'
            if hashlib.sha256(f.read_bytes()).hexdigest() != plan['sha256'][key]:
                raise ValueError(f'Input mismatch: {f}')
        if not audio(row['vg_target']).is_file():
            raise FileNotFoundError(row['vg_target'])
    for c in plan['contents']:
        if not audio(c).is_file() or not audio(c).with_suffix('.txt').is_file():
            raise FileNotFoundError(c)
    return {r['utterance']:r['vg_target'] for r in records}



def run(part, folder, steps, targets, device):
    import time
    import torch
    import librosa
    import soundfile as sf
    import numpy as np
    from vguard import attack
    from vguard.speaker import SpeakerRegistry
    from vguard.audio import restore_protected_crop, load_audio
    from vguard.masking import generate_th
    from vguard.run_state import file_sha256, utterance_seed, write_json
    from vguard.vc.adainvc import load_adainvc, convert
    try:
        from vguard.metrics.staged_1212 import StagedEvaluator
    except ImportError:
        from vguard.metrics.staged import StagedEvaluator
    torch.set_num_threads(1)
    model, config, attr = load_adainvc('checkpoints/adain-vc-official',device)
    model.requires_grad_(False)
    pp=config['preprocess']
    sr=pp['sample_rate']
    kw={k:pp[k] for k in 'sample_rate preemph n_fft hop_length win_length n_mels ref_db max_db top_db'.split()}
    evaluator=StagedEvaluator(folder/f'cache{part}.json',device=device,asr_models=('small.en',))
    bank=np.load('outputs/registry_vc.npz',allow_pickle=True)
    registry=SpeakerRegistry(bank['embeddings'],list(bank['names'])).to(device)
    original=attack._stage2
    def count(*args, **kwargs):
        out=original(*args,**kwargs)
        rounds.append(out[2])
        search.append(dict(weight=float(args[10]), steps=int(out[2]), passed=bool(out[0])))
        return out
    attack._stage2=count
    for u in plan['references'][part::2]:
        work=folder/u
        work.mkdir(exist_ok=True)
        adv = audio(targets[u])
        ref = reference_path(u)
        if (work/'result.json').exists():
            prior = read(work/'result.json')
            if prior.get('steps', plan['vg_steps']) != steps or prior['target'] != adv.stem:
                raise ValueError(f'Incompatible prior run for {u}')
            files = [(work/'reference.wav',prior['ref'])] + [(work/(c+'.wav'),prior['vc'][c]) for c in plan['contents']]
            if all(f.exists() and file_sha256(f)==record['sha256'] for f,record in files):
                continue
        x=load_audio(ref,sr)
        crop,interval=librosa.effects.trim(x,top_db=pp['top_db'])
        th,peak=generate_th(crop,sr,pp['n_fft'],pp['hop_length'],pp['win_length'])
        rounds=[]
        search=[]
        torch.manual_seed(utterance_seed(plan['seed'],u))
        start=time.monotonic()
        a,b=steps
        output=attack.voice_guard_attack(model,torch.from_numpy(crop),th,peak,
            torch.from_numpy(load_audio(adv,sr)),registry,u[:4],plan['eps'],a,b,attr=attr,progress=False,**kw)
        elapsed=time.monotonic()-start
        wav=work/'reference.wav'
        sf.write(wav,restore_protected_crop(x,crop,output['adv_wav'].numpy(),*interval),sr,subtype='PCM_16')
        row=dict(target=adv.stem,stage2=rounds,seconds=elapsed,steps=steps,device=device,
                 search=search,selected_weight=float(output['c']) if output['stage']==2 else None,
                 stage=output['stage'],seed=plan['seed'],eps=plan['eps'],ref=evaluator.score(wav,ref.with_suffix('.txt').read_text().strip()),vc={})
        for c in plan['contents']:
            dst=work/(c+'.wav')
            torch.manual_seed(utterance_seed(plan['seed'],u+':'+c))
            convert(model,config,attr,str(audio(c)),str(wav),str(dst),device)
            row['vc'][c]=evaluator.score(dst,audio(c).with_suffix('.txt').read_text().strip())
        write_json(work/'result.json',row)
        print(u,rounds,round(elapsed),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('part',nargs='?',type=int,choices=[0,1])
    ap.add_argument('--full',action='store_true',help='Use 3000/1500 instead of 300/200 steps')
    ap.add_argument('--check',action='store_true',help='Verify inputs only')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    targets=validate()
    steps=[3000,1500] if args.full else plan['vg_steps']
    folder=base/('vg-full' if args.full else 'vg')
    if args.device=='cpu':
        folder=base/(folder.name+'-cpu')
    print('40 references, 160 conversions, 46 eligible pairs',steps,folder,flush=True)
    if args.check:
        sys.exit(0)
    folder.mkdir(parents=True,exist_ok=True)
    if args.part is not None:
        run(args.part,folder,steps,targets,args.device)
    else:
        os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        jobs=[]
        for i in range(2):
            with (folder/f'{i}.log').open('a') as log:
                jobs.append(subprocess.Popen([sys.executable,'-u',__file__,str(i),*sys.argv[1:]],stdout=log,stderr=subprocess.STDOUT))
        if any(code != 0 for code in [job.wait() for job in jobs]):
            raise RuntimeError('Check VG worker logs')
