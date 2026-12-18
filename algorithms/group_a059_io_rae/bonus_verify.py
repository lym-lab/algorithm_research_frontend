"""Recompute paired outcomes from saved transcripts and verify decoded recordings."""
from collections import Counter
from hashlib import sha256
import csv,json
import numpy as np
from evaluate_asr import word_edits
from evaluate_real_aliases import DATA,DEMO_PASSWORD,read
from bonus_flac import recover,playable
from spoken_alias import unpack

OUT=DATA/"bonus"

def table(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def by_id(name,keys):
    rows=table(name)
    assert len(rows)==len(keys) and {r["id"] for r in rows}==set(keys)
    return {r["id"]:r for r in rows}

def verify():
    plan=read(DATA/"real_ranked/plan.json")
    ids=[i["id"] for i in plan]
    c=by_id("controls",ids)
    t=by_id("transport",ids)
    v={k:by_id("vosk_"+k,ids) for k in ("clean","repeat","bounded","flac")}
    clips=table("context_plus")
    assert len(clips)==192 and len(set(ids))==48
    groups={}
    for ms in (500,1000,2000,0):
        group={r["id"]:r for r in clips if int(r["limit_ms"])==ms}
        assert set(group)==set(ids)
        rows=list(group.values())
        assert all(r["exact"]=="True" and int(r["optimized"])<=int(r["flac"]) for r in rows)
        groups[ms]=[sum(int(r[k])<=4 for r in rows) for k in ("raw_bits","pred_bits")]+[
            sum(int(r[k])<=int(r["public"]) for r in rows) for k in ("flac","optimized")]
    for item in plan:
        key=item["id"]
        name=key+".wav"
        raw=(DATA/item["cohort"]/name).read_bytes()
        public,_=unpack((DATA/"real_results"/name).read_bytes())
        assert sha256(raw).hexdigest()==item["sha256"]==t[key]["original_sha"]
        assert len(public)==int(group[key]["public"])
        for folder in ("flac","optimized"):
            blob=(OUT/folder/(key+".flac")).read_bytes()
            assert recover(blob,DEMO_PASSWORD)==raw and playable(blob)==public
            assert len(blob)==int(group[key][folder])
            if folder=="flac":
                assert sha256(blob).hexdigest()==t[key]["flac_sha"]
        assert t[key]["stripped_rejected"]==t[key]["tamper_rejected"]=="True"
    summary={"fits_raw_pred_flac_optimized":groups,"words":sum(int(r["words"]) for r in c.values())}
    speakers=sorted(set(r["speaker"] for r in c.values()))
    assert len(speakers)==24
    for model in ("wav2vec2","vosk"):
        def transcript(k,method):
            if model=="vosk":
                return v[method][k]["transcript"]
            return t[k]["transcript"] if method=="flac" else c[k][method]
        summary[model]={}
        for method in ["clean","repeat","bounded","flac"]+(["onebit"] if model=="wav2vec2" else []):
            diff=[k for k in ids if transcript(k,method)!=transcript(k,"clean")]
            errors=sum(word_edits(c[k]["reference"].split(),transcript(k,method).split()) for k in ids)
            counts=np.array([sum(c[k]["speaker"]==s for k in diff) for s in speakers])
            trials=np.random.default_rng(2026).choice(counts,(10000,len(speakers))).sum(axis=1)/len(ids)
            summary[model][method]=dict(changed=len(diff),errors=errors,speakers=int(np.count_nonzero(counts)),
                speaker_bootstrap_95=np.quantile(trials,[.025,.975]).tolist(),
                changes_by_cohort=dict(Counter(c[k]["cohort"] for k in diff)))
    for label in ("riff","flac","optimized"):
        ratio=[int(r[label])/int(r["public"]) for r in group.values()]
        summary[label+"_ratio_median_max"]=[float(np.median(ratio)),max(ratio)]
    return summary

if __name__=="__main__":
    result=verify()
    print(json.dumps(result))
    (OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
