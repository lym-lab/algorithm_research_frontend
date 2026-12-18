"""Paired CPU ASR controls. No ASR feedback into the codec."""
import csv, json, sys
from pathlib import Path
import numpy as np
from evaluate_author_samples import wav2vec
from evaluate_asr import tokens, word_edits
from evaluate_real_aliases import DATA, DEMO_PASSWORD, read
from bounded_alias_recovery import restore_alias, _samples
from spoken_alias import _pcm16

OUT = DATA / "bonus"
def run(weights):
    OUT.mkdir(exist_ok=True)
    recognize = wav2vec(weights, DATA / "author_samples/vocab.json")
    with (DATA/"real_predictive/cases.csv").open(encoding="utf-8-sig") as f:
        cases = {r["id"]:r for r in csv.DictReader(f)}
    with (OUT/"controls.csv").open("x",newline="",encoding="utf-8") as f:
        for i,item in enumerate(read(DATA/"real_ranked/plan.json")):
            key=item["id"]
            name=key+".wav"
            raw=(DATA/item["cohort"]/name).read_bytes()
            old=restore_alias((DATA/"real_predictive"/name).read_bytes(),DEMO_PASSWORD)
            x=_samples(raw)
            y=_samples(old)
            case=cases[key]
            a,b=int(case["first"]),int(case["last"])
            assert np.array_equal(x[a:b],y[a:b])
            # Use exactly the same changed sample positions for the one-bit ablation.
            z=x.copy()
            z[x!=y]=(x[x!=y]&-2)|1
            ref=tokens(item["context"].replace("[MASK]",item["keyword"]))
            clean=tokens(recognize(raw))
            row=dict(id=key,speaker=item["speaker"],cohort=item["cohort"],width=int(case["bits_required"]),
                     words=len(ref),reference=" ".join(ref),clean=" ".join(clean),clean_errors=word_edits(ref,clean))
            for label,wav in (("repeat",raw),("bounded",old),("onebit",_pcm16(16000,z))):
                hyp=tokens(recognize(wav))
                row[label]=" ".join(hyp)
                row[label+"_diff"]=word_edits(clean,hyp)
                row[label+"_errors"]=word_edits(ref,hyp)
            if not i:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(i+1,key,flush=True)
if __name__=="__main__":
    run(Path(sys.argv[1]))
