"""Export from the T4 or audit the frozen four-way comparison on CPU."""
import hashlib
import json
from pathlib import Path
import sys
from spectrum_report import quality, paired_interval
from statistics import mean

EVIDENCE = Path('docs/evidence/2026-12-13-blind')
OUT = Path('outputs/spectrum_trial')
METHODS = ('vg', 'projection', 'feedback', 'adaptive')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def score(record, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(path)
    return {k:record[k] for k in ('sha256','asv_ge2e','mos_original','wer_small_en')}


def export():
    result=[]
    base=OUT/'blind'
    for index,u in enumerate(read(OUT/'blind.json')['references']):
        part=f'part-{index%4}'
        files=base/part/u
        raw=read(files/'rows.json')
        vg=base/'vg'/u
        original=read(vg/'result.json')
        feedback=base/'feedback'/part/u
        decision=read(feedback/'decision.json')
        fb=read(feedback/'paired.json')
        adaptive=base/'adaptive2'/u
        new=read(adaptive/'result.json')
        selection=new['selection']
        row=dict(utterance=u,decision=decision,selection=selection,vg_target=original['target'],
                 stage2=original['stage2'],seconds=original['seconds'],controls={},refs={},pairs={})
        paths=[vg,files/'20',feedback,adaptive]
        if decision['selected']=='original':
            paths[2]=paths[1]
        if not selection['accepted']:
            paths[3]=paths[2]
        for i,(name,item) in enumerate(zip(METHODS,[original['ref'],raw[0]['defended'],new['before'],new['after']])):
            row['refs'][name]=score(item,paths[i]/('candidate.wav' if paths[i]==adaptive else 'reference.wav'))
        for p in raw:
            c=p['content']
            row['controls'][c]=score(p['clean_vc'],files/'clean'/(c+'.wav'))
            if not quality(row['controls'][c],u[:4]):
                continue
            q=next(k for k in new['pairs'] if k['content']==c)
            assert q['control']==row['controls'][c]
            values=[original['vc'][c],p['protected_vc'],q['before'],q['after']]
            row['pairs'][c]={n:score(item,path/(c+'.wav')) for n,item,path in zip(METHODS,values,paths)}
        result.append(row)
    print(json.dumps(result))


def audit(plan, rows):
    assert len(rows)==len(set(plan['references']))==40
    assert [r['utterance'] for r in rows]==plan['references']
    assert len(set(plan['contents']))==4
    totals={}
    passes={}
    total=0
    for r in rows:
        owner=r['utterance'][:4]
        assert set(r['controls'])==set(plan['contents'])
        assert set(r['pairs'])=={c for c,v in r['controls'].items() if quality(v,owner)}
        total+=len(r['pairs'])
        s=r['selection']
        d=r['decision']
        assert d['candidates'][d['selected']]==s['old']
        risk=s['old']['value']
        accept=risk>=-.15 and s['keep']>max(.04,s['old']['keep']-.085)
        if accept:
            assert abs(s['value']-.6*max(s['probes'])-.2*sum(s['probes']))<1e-6
            accept=s['value']<risk-plan['adaptive_cutoff']
        assert accept==s['accepted']
        for scores in [r['refs'],*r['pairs'].values()]:
            assert set(scores)==set(METHODS)
            if not accept:
                assert scores['feedback']==scores['adaptive']
            if d['selected']=='original':
                assert scores['feedback']==scores['projection']
    for m in METHODS:
        good={r['utterance'] for r in rows if quality(r['refs'][m],r['utterance'][:4])}
        pairs={(r['utterance'],c):p[m] for r in rows for c,p in r['pairs'].items()}
        passed={(u,c) for (u,c),p in pairs.items() if u in good and not quality(p,u[:4])}
        passes[m]=passed
        totals[m]=dict(eligible=total,success=len(passed),quality=len(good),
                       identity=sum(pairs[u,c]['asv_ge2e']!=u[:4] for u,c in passed),
                       mos=round(mean(r['refs'][m]['mos_original'] for r in rows),5),
                       wer=round(mean(r['refs'][m]['wer_small_en'] for r in rows),5))
    for m in METHODS[:-1]:
        a,b=passes[m],passes['adaptive']
        totals[m]['adaptive_difference']=dict(gains=len(b-a),losses=len(a-b),
            interval=paired_interval(rows,dict(before=a,after=b)))
    return totals


if __name__=='__main__':
    if '--export' in sys.argv:
        export()
    else:
        print(json.dumps(audit(read(EVIDENCE/'blind.json'),read(EVIDENCE/'results.json')),indent=2))
