"""Recalculate the same full-quality endpoint on identical clean controls."""
import argparse
import json
import statistics as stats
import random
import math
from collections import Counter
from pathlib import Path


def quality(s, owner):
    if not all(math.isfinite(s[key]) for key in ('mos_original','wer_small_en')):
        raise ValueError('Nonfinite score')
    return s['asv_ge2e']==owner and s['mos_original']>=3 and s['wer_small_en']<=.10


def paired_interval(rows,passed):
    counts=Counter()
    diff=Counter()
    for row in rows:
        counts[row['utterance'][:4]]+=len(row['pairs'])
    for role,sign in [('before',-1),('after',1)]:
        for u,_ in passed[role]:diff[u[:4]]+=sign
    rng=random.Random(20261212)
    estimates=[]
    for _ in range(5000):
        sample=rng.choices(sorted(counts),k=len(counts))
        denominator=sum(counts[s] for s in sample)
        if denominator:estimates.append(100*sum(diff[s] for s in sample)/denominator)
    if not estimates:return None
    bounds=stats.quantiles(estimates,n=40,method='inclusive')
    return [round(v,2) for v in (bounds[0],bounds[-1])]


def report(rows):
    pairs=[(row,p) for row in rows for p in row['pairs']]
    if len(set(r['utterance'] for r in rows))!=len(rows):raise ValueError('Duplicate reference')
    if len(set((r['utterance'],p['content']) for r,p in pairs))!=len(pairs):raise ValueError('Duplicate pair')
    totals={};passed={}
    for role,flag in [('before','old'),('after','new')]:
        good={r['utterance'] for r in rows if quality(r[role],r['utterance'][:4])}
        passed[role]=set();changed=0
        for r,p in pairs:
            u=r['utterance'];s=u[:4]
            if not quality(p['control'],s):raise ValueError('Ineligible control included')
            success=u in good and not quality(p[role],s)
            if success!=p[flag]['paper_full_screen']:raise ValueError('Gate mismatch')
            if success:
                passed[role].add((u,p['content']))
                changed+=p[role]['asv_ge2e']!=s
        totals[role]=dict(success=len(passed[role]),eligible=len(pairs),identity_changes=changed,
            quality=len(good),refs=len(rows),mos=round(stats.mean(r[role]['mos_original'] for r in rows),5),
            wer=round(stats.mean(r[role]['wer_small_en'] for r in rows),5))
    b,a=totals['before'],totals['after']
    advance=bool(pairs) and (20*(a['success']-b['success'])>=len(pairs)
        and a['identity_changes']>b['identity_changes'] and a['quality']>=b['quality']
        and a['mos']>=b['mos']-.05 and a['wer']<=b['wer']+.005)
    return dict(**totals,gains=[list(k) for k in sorted(passed['after']-passed['before'])],
                losses=[list(k) for k in sorted(passed['before']-passed['after'])],
                interval_pp=paired_interval(rows,passed),passed_rule=advance)


def exact_fallback(rows, choices):
    """Replay recorded decisions as a literal pass-through when no change was selected."""
    out=[]
    for r in rows:
        if choices[r['utterance']]['selected']=='original':
            pairs=[dict(p,after=p['before'],new=p['old']) for p in r['pairs']]
            out.append(dict(r,after=r['before'],pairs=pairs))
        else:
            out.append(r)
    return out


def audit_saved(folder):
    profiles=sorted(folder.glob('*-dev.json'))
    if (folder/'screen-fresh.json').exists():profiles.append(folder/'screen-fresh.json')
    if (folder/'feedback-confirm.json').exists():profiles.append(folder/'feedback-confirm.json')
    if (folder/'feedback-extension.json').exists():profiles.append(folder/'feedback-extension.json')
    repeat=[]
    for profile in profiles:
        split=profile.stem.split('-')[-1]
        prefix='feedback' if profile.stem.startswith('feedback-') else 'screen'
        archive=json.loads((folder/f'{prefix}-{split}-audit.json').read_text(encoding='utf8'))
        rows=json.loads(profile.read_text(encoding='utf8'))
        controls={(c['utterance'],c['content']):c for c in archive['controls']}
        expected={k for k,c in controls.items() if quality(c,k[0][:4])}
        actual={(r['utterance'],p['content']):p['control'] for r in rows for p in r['pairs']}
        names={r['utterance'] for r in rows}
        sources={'p226_002','p227_002','p225_003','p226_004'}
        size=160 if split=='extension' else 40
        if len(names)!=size or len(archive['controls'])!=size*4 or set(controls)!={(u,c) for u in names for c in sources}:
            raise ValueError('Incomplete cohort')
        if actual.keys()!=expected or any(any(v!=controls[k][key] for key,v in s.items()) for k,s in actual.items()):
            raise ValueError('Control does not match archived score')
        if split in ('fresh','confirm'):
            plan=json.loads((folder/(split+'.json')).read_text(encoding='utf8'))
            if set(plan['references'])!=names:raise ValueError('Unexpected repeat cohort')
        summary=report(rows)
        if profile.name.startswith(prefix+'-') and any(archive['results'][k]!=v for k,v in summary.items()):
            raise ValueError('Saved result differs from recomputation')
        if profile.name.startswith(prefix+'-'):
            rows=exact_fallback(rows,archive['choices'])
            summary=report(rows)
        if prefix=='feedback' and split in ('dev','extension'):
            repeat.extend(rows)
        print(profile.stem,json.dumps(summary))
    if len(repeat)==200:
        history=json.loads((folder.parent/'2026-12-12-expanded/paired-scores.json').read_text(encoding='utf8'))['rows']
        eligible={(r['utterance'],r['content']):r for r in history if r['gates']['clean_full_quality_ok']}
        if set(eligible)!={(r['utterance'],p['content']) for r in repeat for p in r['pairs']}:
            raise ValueError('Original full denominator changed')
        for r in repeat:
            for p in r['pairs']:
                original=eligible[r['utterance'],p['content']]
                for stored,key in ((p['control'],'clean_vc'),(p['before'],'protected_vc'),(r['before'],'defended')):
                    if any(v!=original[key][k] for k,v in stored.items()):raise ValueError('Original pair changed')
        print('feedback-replay',json.dumps(report(repeat)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);args=ap.parse_args()
    base=args.folder
    if (base/'screen-dev-audit.json').exists():
        audit_saved(base)
        return
    rows=[json.loads(p.read_text(encoding='utf8')) for p in sorted(base.glob('part-*/*/paired.json'))]
    if not rows:rows=json.loads((base/'paired.json').read_text(encoding='utf8'))
    summary=report(rows)
    print(json.dumps(summary))
    if (base/'part-0').exists():
        for r in rows:
            for entry in [r['before'],r['after']]+[p[k] for p in r['pairs'] for k in ('control','before','after')]:
                for k in list(entry):
                    if k not in ('asv_ge2e','mos_original','wer_small_en','sha256'):del entry[k]
        (base/'paired.json').write_text(json.dumps(rows,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':main()
