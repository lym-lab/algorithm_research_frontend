"""Fresh-utterance randomized shift stress test for an optional dense fallback."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import random
import tempfile
import time

from experiments.run import load_clips,stable_seed
from experiments.summarize import cluster_interval
from watermark.baseline import _read_wav,_write_wav,embed
from .sync_qim import dense_fallback, empty_result, fixed, search, select


def second_clip_per_speaker(manifests):
    plans=load_clips(manifests,split="test",per_speaker=2)
    seen=set()
    for path, row in plans:
        key=row["official_subset"],row["speaker_id"]
        if key in seen:
            yield path,row
        else:
            seen.add(key)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test",type=Path,nargs=2,required=True)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cohort=list(second_clip_per_speaker(a.test))
    threshold=json.loads(a.selection.read_text())["selection"]["threshold"]
    rows=[]
    with tempfile.TemporaryDirectory() as temp:
        source,marked,received=(Path(temp)/k for k in ("source.wav","marked.wav","received.wav"))
        for j,(path,info) in enumerate(cohort):
            raw=_read_wav(path)[:144000]
            for width in (8,32):
                key=stable_seed(9534,info["sample"],width)
                offset=random.Random(key).randint(241,7183)
                bits=f"{random.Random(key+1).getrandbits(width):0{width}b}"
                _write_wav(source,raw)
                try:
                    embed(source,marked,bits)
                    marked_audio=_read_wav(marked)
                    error=None
                except ValueError as exc:
                    marked_audio=None
                    error=str(exc)
                for kind,expected,art in (("random_cut",bits,marked_audio),("unmarked_random_cut",None,raw)):
                    atr=[]
                    if art is None:
                        atr=[(name,empty_result(width),None) for name in ("fixed","coarse","dense_fallback")]
                    else:
                        _write_wav(received,art[offset:])
                        verify=_read_wav(received)
                        started=time.perf_counter()
                        anch=fixed(verify,width,.28)
                        atr.append(("fixed",anch,(time.perf_counter()-started)*1000))
                        started=time.perf_counter()
                        states=search(verify,width,.28)
                        coarse=select(states,width,threshold)
                        atr.append(("coarse",coarse,(time.perf_counter()-started)*1000))
                        fallback=dense_fallback(verify,width,.28,states,threshold)
                        atr.append(("dense_fallback",fallback,(time.perf_counter()-started)*1000))
                    for name,result,ms in atr:
                        raw_bits=result["candidate_bits"]
                        decoded=result["decoded_bits"]
                        accepted=result["verified_watermark"]
                        rows.append(dict(info,kind=kind,width=width,seed=key,offset_samples=offset,
                                         duration_s=len(raw)/24000,expected=expected,decoded=decoded,
                                         candidate_bits=raw_bits,decoder=name,search_ms=ms,
                                         embed_error=error if expected else None,
                                         complete=int(accepted==expected) if expected else None,
                                         false_accept=int(accepted is not None) if expected is None else None,
                                         candidate_ber=sum(x!=y for x,y in zip(raw_bits,expected))/width if expected and raw_bits else None,
                                         erasure_rate=decoded.count("?")/width if art is not None else None,
                                         dense_extra_phases=result.get("dense_phases"),dense_crc_qualified=result.get("dense_crc_qualified"),
                                         ambiguity=result.get("ambiguous_payload")))
            print(f"Dense stress {j+1}/{len(cohort)}",flush=True)
    with a.out.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in ("fixed","coarse","dense_fallback"):
        data=[r for r in rows if r["decoder"]==method]
        marked=[r for r in data if r["expected"] is not None]
        unmarked=[r for r in data if r["expected"] is None]
        print(method,sum(r["complete"] for r in marked),len(marked),
              "false accepts",sum(r["false_accept"] for r in unmarked),len(unmarked),
              "cluster CI",cluster_interval(marked,"complete"))

if __name__=="__main__":
    main()
