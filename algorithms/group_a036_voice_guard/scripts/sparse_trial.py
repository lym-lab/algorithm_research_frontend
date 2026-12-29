"""Paired development trial on archived AdaIN controls. Run from project root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
DATA = Path('outputs/expanded_20261212')
OUT = Path('outputs/spectrum_trial')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audio(u):
    rel = Path(u[:4])/(u+'.wav')
    local = DATA/'VCTK22'/rel
    return local if local.exists() else Path('data/VCTK22')/rel


def fresh_group(work,u,model,config,attr,evaluator):
    import numpy as np
    from vguard.run_state import file_sha256
    import importlib
    from vguard.metrics import staged
    if (ROOT/'vguard/metrics/staged_1212.py').exists():
        from vguard.metrics import staged_1212 as staged
    sys.modules['vguard.metrics.staged']=staged
    sys.path.insert(0,str(ROOT/'scripts'))
    source='expanded_validation_parallel' if (ROOT/'scripts/expanded_validation_parallel.py').exists() else 'expanded_validation'
    old=importlib.import_module(source)
    old.audio=lambda key: OUT/'VCTK22'/key[:4]/(key+'.wav') if key==u else audio(key)
    plan=read(OUT/(work.parent.parent.name+'.json'))
    for path in (old.audio(u),old.audio(u).with_suffix('.txt')):
        assert file_sha256(path)==plan['sha256'][path.relative_to(OUT).as_posix()]
    parent=read(old.PARENT)
    assert set(plan['contents'])==set(parent['evaluation_contents'])
    protocol=dict(profiles=[20],contents=plan['contents'],seed=20261212,strong_steps=300,conceal_steps=200)
    work.mkdir(parents=True,exist_ok=True)
    if not (work/'rows.json').exists():
        with np.load(parent['native_target_bank']) as bank:
            old.run_case(work,u,model,config,attr,bank,parent,evaluator,protocol,config['preprocess']['sample_rate'],config['preprocess'])
    return read(work/'rows.json')


def compute(args):
    import torch, librosa, soundfile as sf
    from vguard.audio import load_audio, restore_protected_crop
    from vguard.masking import generate_th
    import vguard
    vguard.__path__.append(str(OUT.resolve()/'vguard'))
    if (ROOT/'vguard/metrics/staged_1212.py').exists():
        from vguard.metrics.staged_1212 import StagedEvaluator, gates
    else:
        from vguard.metrics.staged import StagedEvaluator, gates
    from vguard.run_state import file_sha256, write_json, utterance_seed
    from vguard.vc.adainvc import convert, load_adainvc
    from vguard.sparse_projection import sensitive_projection
    torch.set_num_threads(1)
    model, config, attr = load_adainvc('checkpoints/adain-vc-official', 'cuda')
    pp=config['preprocess']; sr=pp['sample_rate']
    out=OUT/args.split/args.profile/f'part-{args.part}'
    out.mkdir(parents=True,exist_ok=True)
    evaluator=StagedEvaluator(out/'cache.json',asr_models=('small.en',))
    fresh=args.split in ('fresh','confirm','blind')
    folder=(OUT if fresh else DATA)/args.split/f'part-{args.part}'
    if fresh:
        refs=read(OUT/(args.split+'.json'))['references'][args.part::4]
    else:
        old=read(folder/'results.json')['rows']
        refs=list(dict.fromkeys(row['utterance'] for row in old))
    begin=time.monotonic()
    for u in refs:
        target=out/u;target.mkdir(exist_ok=True)
        if (target/'paired.json').exists():continue
        group=fresh_group(folder/u,u,model,config,attr,evaluator) if fresh else [r for r in old if r['utterance']==u]
        assert len(group)==4 and all(r['profile']=='20' for r in group)
        original=folder/u/'clean/reference.wav';prior=folder/u/'20/reference.wav'
        assert file_sha256(original)==group[0]['original']['sha256']
        assert file_sha256(prior)==group[0]['defended']['sha256']
        full=load_audio(OUT/'VCTK22'/u[:4]/(u+'.wav') if fresh else audio(u),sr)
        crop,(l,r)=librosa.effects.trim(full,top_db=pp['top_db'])
        theta,peak=generate_th(crop,sr,pp['n_fft'],pp['hop_length'],pp['win_length'])
        previous=load_audio(prior,sr)[l:r]
        decision=None
        if args.profile in ('screen','feedback'):
            from trial_alternatives import screen
            protected,decision=screen(u,model,config,attr,full,l,r,previous,theta,peak,evaluator.ecapa,target,args.profile)
            write_json(target/'decision.json',decision)
        elif args.profile=='sparse20':
            protected=sensitive_projection(model,crop,previous,theta,peak,attr,pp)
        else:
            from trial_alternatives import alternative
            protected=alternative(args.profile,u,model,crop,previous,theta,peak,attr,pp)
        wav=target/'reference.wav'
        if (decision and decision['selected']=='original') or protected is previous:
            shutil.copyfile(prior,wav)
        else:
            sf.write(wav,restore_protected_crop(full,crop,protected,l,r),sr,subtype='PCM_16')
        unchanged=file_sha256(wav)==group[0]['defended']['sha256']
        defended=group[0]['defended'] if unchanged else evaluator.score(wav,group[0]['original']['reference'])
        scored=[]
        for row in group:
            if not row['gates']['clean_full_quality_ok']:continue
            c=row['content'];vc=target/(c+'.wav')
            assert file_sha256(folder/u/'clean'/(c+'.wav'))==row['clean_vc']['sha256']
            if unchanged:
                test=row['protected_vc']
                assert file_sha256(folder/u/'20'/(c+'.wav'))==test['sha256']
            else:
                torch.manual_seed(utterance_seed(20261212,u+':'+c))
                convert(model,config,attr,str(audio(c)),str(wav),str(vc),'cuda')
                test=evaluator.score(vc,row['clean_vc']['reference'])
            flags=gates(u,row['original'],row['clean_vc'],defended,test)
            scored.append(dict(content=c,control=row['clean_vc'],before=row['protected_vc'],after=test,
                               old=row['gates'],new=flags))
        result=dict(utterance=u,before=group[0]['defended'],after=defended,pairs=scored)
        write_json(target/'paired.json',result)
        print(u,len(scored),sum(r['new']['paper_full_screen'] for r in scored),round(time.monotonic()-begin,1),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('split');ap.add_argument('profile');ap.add_argument('--part',type=int)
    args=ap.parse_args()
    if args.part is not None:
        compute(args);return
    out=OUT/args.split/args.profile;out.mkdir(exist_ok=True,parents=True)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    jobs=[]
    for index in range(4):
        with (out/f'{index}.log').open('a') as log:
            jobs.append(subprocess.Popen([sys.executable,'-u',__file__,args.split,args.profile,'--part',str(index)],stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in jobs]
    if any(codes):raise RuntimeError(codes)


if __name__=='__main__':main()
