"""Verify full segment/seed coverage, summarize bit and image accuracy by attack."""
from pathlib import Path
import json
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import ttest_rel
from summarize_a48_b import aggregate, table, CLASSIFICATION_METRICS
from n038b.a48_data import OUT, SEEDS, require, write_json
from n038b.metrics import summarize
from n038b.attacks import EXTENDED

GROUPS = ('main','attack_mp3','attack_time_scale','attack_filter')


def main(extended=False):
    prefix='extended' if extended else 'attack'
    results = []
    coverage = {}
    reference = {s:json.loads((OUT/'replay'/f'seed{s}.json').read_text(encoding='utf8')) for s in SEEDS}
    for path in sorted((OUT/('extended' if extended else 'robustness')).glob('*/seed*.json')):
        doc = json.loads(path.read_text(encoding='utf8'))
        if not doc.get('complete'):
            continue
        require(doc.get('spec',{}).get('protocol') == 'a48-pcm16-prepost-v2',
                'Unexpected attack protocol: ' + str(doc.get('spec',{}).get('protocol')))
        rows = doc['segments']
        seed = doc['spec']['seed']
        ref = reference[seed]
        require(ref['input_id']==doc['spec']['input_id'] and len(rows)==344, 'Wrong input set')
        for a,b in zip(rows,ref['records'],strict=True):
            require(all(a[k]==b[k] for k in ('id','start','stop','target_digest','verified_export','selection_overlap')),
                    'Mismatched segment or payload')
        for name in rows[0]['results']:
            coverage.setdefault(name,[]).append(seed)
            for scope in ('full','nonoverlap','matched_files'):
                subset=[r for r in rows if scope=='full' or (scope=='nonoverlap' and not r['selection_overlap'])
                        or (scope=='matched_files' and r['verified_export'])]
                for attack in (EXTENDED if extended else GROUPS):
                    values=aggregate([r['results'][name][attack] for r in subset])
                    if name in ('a_local','dcnn') and attack=='main' and scope=='full':
                        if name=='a_local':
                            clean=ref['local_errors']
                        else:
                            fit=OUT/'runs/dcnn'/f'seed{seed}/report.json'
                            clean=json.loads(fit.read_text(encoding='utf8'))['validation']['full']['errors']
                    else:
                        clean=None
                    results.append(dict(name=name,scope=scope,condition=attack,seed=seed,**values,
                                        clean_error_delta=values['errors']-clean if clean is not None else None,
                                        snr_db=10*np.log10(sum(r['signal_energy'] for r in subset)/
                                                           sum(r['error_energy'] for r in subset))))
    require(set(coverage)=={'a_local','dcnn','phase','qim','ssaw'} and
            all(sorted(seeds)==list(SEEDS) for seeds in coverage.values()),'Incomplete method or seed coverage')
    table(OUT/(prefix+'_by_seed.csv'),results)
    groups=defaultdict(dict)
    for row in results:
        key=(row['name'],row['condition'],row['scope'])
        require(row['seed'] not in groups[key],'Duplicated seed')
        groups[key][row['seed']]=row
    stats=[]
    for (name,condition,scope),entries in sorted(groups.items()):
        if sorted(entries)!=list(SEEDS):
            continue
        rows=[entries[s] for s in SEEDS]
        desc=summarize([r['ber'] for r in rows])
        main_group=groups.get(('a_local',condition,scope),{})
        diff=p=None
        if sorted(main_group)==list(SEEDS):
            a=np.array([entries[s]['ber'] for s in SEEDS])
            b=np.array([main_group[s]['ber'] for s in SEEDS])
            diff=float((a-b).mean())
            if np.ptp(a-b)>0:
                p=float(ttest_rel(a,b).pvalue)
        row=dict(name=name,condition=condition,scope=scope,seeds=len(rows),
                 bits=sum(r['bits'] for r in rows),errors=sum(r['errors'] for r in rows),
                 ber=desc['mean'],sd=desc['std'],ci95_lo=desc['ci_low'],ci95_hi=desc['ci_high'],
                 delta_vs_local_A=diff,paired_p=p,exact_images=sum(r['exact_images'] for r in rows),
                 images=sum(r['n'] for r in rows),undecodable=sum(r['undecodable'] for r in rows),
                 snr_db=float(np.mean([r['snr_db'] for r in rows])))
        for k in ('accuracy','precision','recall','f1'):
            row[k]=float(np.mean([r[k] for r in rows]))
        for metric in CLASSIFICATION_METRICS:
            values=[float(r[metric]) for r in rows]
            stat=summarize(values)
            row[metric+'_mean']=stat['mean']
            row[metric+'_sd']=stat['std']
        stats.append(row)
    table(OUT/(prefix+'_summary.csv'),stats)
    write_json(OUT/(prefix+'_coverage.json'),coverage)
    print(coverage)
    for row in stats:
        if row['scope']=='full':
            print(row['name'],row['condition'],round(row['ber'],6),row['exact_images'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--extended',action='store_true')
    main(parser.parse_args().extended)
