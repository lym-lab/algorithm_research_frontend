"""Audit actual paired coverage. Never combine missing seeds or treat blocks as trials."""
from pathlib import Path
import csv
import json
import sys
import zipfile

import numpy as np
from scipy.stats import ttest_rel

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48_data import ROOT, OUT, SEEDS, require, write_json, sha
from n038b.metrics import summarize

CLASSIFICATION_METRICS = ('accuracy', 'precision', 'recall', 'sensitivity',
                           'specificity', 'f1', 'fpr', 'fnr', 'mcc', 'kappa')


def reference_for(name):
    """Reference group used for the paired BER comparison."""
    if name.startswith('act_'):
        return 'adam'
    if name.startswith('dcnn_act_'):
        return 'dcnn'
    return 'a_local'


def aggregate(rows):
    a,b,c,d=[sum(r[k] for r in rows) for k in ('tp','tn','fp','fn')]
    n=a+b+c+d
    require(n==len(rows)*1024, 'Invalid segment counts')
    expected=((a+c)*(a+d)+(b+d)*(b+c))/n**2
    def ratio(x,y):
        return float(x/y) if y else None
    return dict(n=len(rows),bits=n,errors=c+d,ber=(c+d)/n,accuracy=(a+b)/n,
                precision=ratio(a,a+c),recall=ratio(a,a+d),sensitivity=ratio(a,a+d),specificity=ratio(b,b+c),
                f1=ratio(2*a,2*a+c+d),fpr=ratio(c,b+c),fnr=ratio(d,a+d),
                mcc=ratio(a*b-c*d, np.sqrt(float(a+c)*(a+d)*(b+c)*(b+d))),
                kappa=ratio((a+b)/n-expected,1-expected),tp=a,tn=b,fp=c,fn=d,
                exact_images=sum(r['pixel_errors']==0 for r in rows),
                undecodable=sum(r['pixel_errors'] is None for r in rows))


def table(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    report=json.loads((OUT/'data_verified.json').read_text(encoding='utf8'))
    replay={}
    mismatches=[]
    for seed in SEEDS:
        local=json.loads((OUT/'replay'/f'seed{seed}.json').read_text(encoding='utf8'))
        replay[seed]=local
        for r in local['records']:
            if not r['counts_match']:
                mismatches.append(dict(seed=seed,**r))
    table(OUT/'replay_differences.csv',mismatches)
    byseed=[]
    byrecord=[]
    for seed,ref in replay.items():
        local=ref['records']
        # The project cipher is bijective on valid ciphertexts only up to the
        # random nonce, so a nonzero bit error alone does not determine image recovery.
        for r in local:
            r.setdefault('pixel_errors',None)
        def record(name,rows,train=None):
            require([(r['id'],r['start'],r['stop']) for r in rows]==
                    [(r['id'],r['start'],r['stop']) for r in local], 'Interval mismatch')
            for split,subset in [('full',rows),('nonoverlap',[r for r in rows if not r['selection_overlap']]),
                                 ('matched_files',[r for r in rows if r['verified_export']])]:
                agg=aggregate(subset)
                if name=='a_local' and 'image_evaluated' not in rows[0]:
                    agg['exact_images']=agg['undecodable']=None
                byseed.append(dict(name=name,seed=seed,scope=split,**agg,
                                   best_epoch=train['best_epoch'] if train else None,
                                   training_s=train['elapsed_train_s'] if train else None,
                                   inference_s=train['inference_s'] if train else None,
                                   sampled_peak_MiB=train['peak_rss_sampled']/2**20 if train else None))
            for sid in dict.fromkeys(r['id'] for r in rows):
                subset=[r for r in rows if r['id']==sid]
                agg=aggregate(subset)
                if name=='a_local' and 'image_evaluated' not in rows[0]:
                    agg['exact_images']=agg['undecodable']=None
                byrecord.append(dict(name=name,seed=seed,id=sid,**agg))
        record('a_local',local)
        for path in sorted((OUT/'runs').glob(f'*/seed{seed}/report.json')):
            run=json.loads(path.read_text(encoding='utf8'))
            require(run['input_id']==ref['input_id'] and not run['test_accessed'] and run['seed']==seed
                    and run['checkpoint_sha256']==sha((path.parent/run['weights']).read_bytes()), 'Different run')
            record(run['name'],run['segments'],run)
    table(OUT/'by_seed.csv',byseed)
    table(OUT/'by_recording.csv',byrecord)
    stats=[]
    for scope in ('full','nonoverlap','matched_files'):
        selected=[r for r in byseed if r['scope']==scope]
        for name in sorted(set(r['name'] for r in selected)):
            rows=[r for r in selected if r['name']==name]
            if tuple(r['seed'] for r in rows)!=SEEDS:
                continue
            reference=reference_for(name)
            ref=[r for r in selected if r['name']==reference]
            if tuple(r['seed'] for r in ref)!=SEEDS:
                continue
            a=np.array([r['ber'] for r in rows])
            b=np.array([r['ber'] for r in ref])
            diff=a-b
            desc=summarize(a.tolist())
            row=dict(name=name,scope=scope,seeds=len(rows),errors=sum(r['errors'] for r in rows),
                     bits=sum(r['bits'] for r in rows),ber_mean=desc['mean'],ber_sd=desc['std'],
                     ci95_lo=desc['ci_low'],ci95_hi=desc['ci_high'],reference=reference,
                     paired_ber_delta=float(diff.mean()),
                     p_two_sided=float(ttest_rel(a,b).pvalue) if np.ptp(diff)>0 else None,
                     exact_images=sum(r['exact_images'] for r in rows) if rows[0]['exact_images'] is not None else None,
                     images=sum(r['n'] for r in rows),
                     training_mean_s=float(np.mean([r['training_s'] for r in rows])) if rows[0]['training_s'] else None)
            for metric in CLASSIFICATION_METRICS:
                values=[float(r[metric]) for r in rows]
                summary_stat=summarize(values)
                row[metric+'_mean']=summary_stat['mean']
                row[metric+'_sd']=summary_stat['std']
            stats.append(row)
    table(OUT/'summary.csv',stats)
    summary=dict(scope='A48 short-clip training and full validation, fixed split, no test',
                 differing_wav=report['validation_differences'],matched_counts=3440-len(mismatches),
                 archived_total_errors=sum(r['archived_errors'] for r in replay.values()),
                 local_total_errors=sum(r['local_errors'] for r in replay.values()),
                 mismatches_by_seed={str(seed):344-ref['matched_segments'] for seed,ref in replay.items()},
                 runs={name:sum(r['name']==name and r['scope']=='full' for r in byseed)
                       for name in sorted({r['name'] for r in byseed})},
                 stats=stats)
    write_json(OUT/'summary.json',summary)
    print(summary['runs'])
    for row in stats:
        if row['scope']=='full':
            print(row['name'],row['errors'],row['bits'],row['ber_mean'],row['p_two_sided'])


if __name__=='__main__':
    main()
