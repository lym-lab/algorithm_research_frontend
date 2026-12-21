"""Validation-only selection and independent held-out sync evaluation."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import tempfile
import time

import numpy as np

from experiments.run import load_clips, stable_seed
from quality import WidebandPESQ
from watermark.baseline import _read_wav, _write_wav, embed
from .sync_qim import empty_result, fixed, phase_evidence, search, select

PROTOCOLS=("clean","crop20","crop40","crop100","crop480","random_crop","pad77","pad130")
THRESHOLDS=(.65,.72,.78,.84,.90)


def distort(signal, name, seed):
    if name=="clean":
        return signal,0
    if name=="random_crop":
        count=random.Random(seed).randint(240,7200)
        return signal[count:],-count
    count=round(float(name.removeprefix("crop").removeprefix("pad"))*24)
    if name.startswith("crop"):
        return signal[count:],-count
    return np.pad(signal,(count,0))[:len(signal)],count


def evaluate_one(signal, width, strength, expected, settings, row):
    started=time.perf_counter()
    anchor=fixed(signal,width,strength) if signal is not None else empty_result(width)
    base_ms=(time.perf_counter()-started)*1000 if signal is not None else None
    started=time.perf_counter()
    phase_zero=phase_evidence(signal,0,width,strength) if signal is not None else []
    phase_zero_ms=(time.perf_counter()-started)*1000
    started=time.perf_counter()
    grouped=search(signal,width,strength) if signal is not None else {}
    elapsed=(time.perf_counter()-started)*1000 if signal is not None else None
    experiments=[("fixed",None,anchor,base_ms)]
    for threshold in settings:
        if signal is not None:
            tick=time.perf_counter()
            packet=select({0:phase_zero},width,threshold,True)
            packet_ms=phase_zero_ms+(time.perf_counter()-tick)*1000
        else:
            packet,packet_ms=empty_result(width),None
        tick=time.perf_counter()
        full=select(grouped,width,threshold)
        full_ms=elapsed+(time.perf_counter()-tick)*1000 if elapsed is not None else None
        experiments.extend([
            ("packet_only",threshold,packet,packet_ms if signal is not None else None),
            ("blind_sync",threshold,full,full_ms),
        ])
    for method,threshold,decision,ms in experiments:
        raw=decision["candidate_bits"]
        decoded=decision["decoded_bits"]
        verified=decision["verified_watermark"]
        control=expected is None
        match=int(verified==expected and verified is not None)
        yield {
            **row,"method":method,"mean_vote_threshold":threshold,"expected_bits":expected,
            "candidate_bits":raw,"decoded_bits":decoded,"verified_watermark":verified,
            "candidate_ber":None if control or not raw else sum(a!=b for a,b in zip(raw,expected))/width,
            "erasure_rate":decoded.count("?")/width if signal is not None else None,
            "failure_or_bitloss":None if control else sum(a!=b for a,b in zip(decoded,expected))/width,
            "complete":None if control else match,"false_accept":int(verified is not None) if control else None,
            "extraction_ms":ms,"packet_rotation":decision.get("packet_rotation"),
            "recovered_phase_samples":decision.get("phase_samples"),"candidates":decision.get("candidates"),
            "crc_qualified":decision.get("crc_qualified"),"ambiguous":decision.get("ambiguous_payload"),
            "marker_match":decision["marker_match"],"crc_match":decision["checksum_match"],
            "effective_recovered_bps":None if control else match*width/max(row["source_samples"]/24000,1e-9),
        }


def study(clips, split, settings, work):
    dates=[]
    quality=WidebandPESQ(True)
    original_path,marked_path,attacked_path=(work/p for p in ("original.wav","marked.wav","attacked.wav"))
    for index,(path,clip) in enumerate(clips):
        original=_read_wav(path)
        protocol=[(.28,8,"up_to_8s"),(.28,32,"up_to_8s")]
        if split=="validation" and index<4:
            protocol.extend([(.42,8,"up_to_8s"),(.42,32,"up_to_8s"),
                             (.28,8,"two_packet_budget"),(.28,32,"two_packet_budget")])
        for strength,width,budget in protocol:
            cap=192000 if budget=="up_to_8s" else (16+width)*960
            source=original[:cap]
            bits=f"{random.Random(stable_seed(411,clip['sample'],width)).getrandbits(width):0{width}b}"
            _write_wav(original_path,source)
            try:
                info=embed(original_path,marked_path,bits,strength=strength)
                marked=_read_wav(marked_path)
                message=None
                state,pesq,_=quality.compare(source,marked)
                snr=float(10*np.log10(max(np.sum(source**2),1e-18)/max(np.sum((source-marked)**2),1e-18)))
            except ValueError as exc:
                marked,info,snr,pesq,state,message=None,{},None,None,"not_embedded",str(exc)
            shared={**clip,"study_split":split,"width":width,"strength":strength,"repetition_budget":budget,
                    "source_samples":len(source),"actual_packet_budget":len(source)//(480*(16+width)),
                    "snr_db":snr,"quality_pesq":pesq,"pesq_status":state,"embed_error":message}
            attacks = PROTOCOLS if budget=="up_to_8s" and strength==.28 else ("crop100","random_crop","pad77")
            variants=[(name,bits,marked) for name in attacks]
            if budget=="up_to_8s" and strength==.28:
                variants.extend((name,None,source) for name in ("clean","random_crop","pad77"))
            for name,expected,audio in variants:
                key=stable_seed(442,clip["sample"],name)
                _,shift=distort(source,name,key)
                processed=None
                if audio is not None:
                    processed,_=distort(audio,name,key)
                    _write_wav(attacked_path,processed)
                    processed=_read_wav(attacked_path)
                row={**shared,"attack":name,"attack_seed":key,"applied_shift_samples":shift,
                     "received_samples":None if processed is None else len(processed)}
                dates.extend(evaluate_one(processed,width,strength,expected,settings,row))
        print(f"sync {split}: {index+1}/{len(clips)}",flush=True)
    return dates


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in ("study_split","method","mean_vote_threshold","width","strength",
                                           "repetition_budget","attack"))].append(row)
    out=[]
    for keys,data in groups.items():
        marked=[r for r in data if r["expected_bits"] is not None]
        controls=[r for r in data if r["expected_bits"] is None]
        used=[r for r in marked if r["embed_error"] is None]
        def average(subset,key):
            vs=[r[key] for r in subset if r[key] is not None]
            return sum(vs)/len(vs) if vs else None
        out.append({**dict(zip(("study_split","method","mean_vote_threshold","width","strength","repetition_budget","attack"),keys)),
                    "planned":len(marked),"embedded":len(used),"complete":sum(r["complete"] for r in marked),
                    "unmarked":len(controls),"false_accept":sum(r["false_accept"] for r in controls),
                    "candidate_ber":average(marked,"candidate_ber"),"erasure_rate":average(marked,"erasure_rate"),
                    "extraction_ms":average(data,"extraction_ms"),
                    "effective_recovered_bps":average(marked,"effective_recovered_bps"),
                    "snr_db":average(used,"snr_db"),"pesq":average(used,"quality_pesq")})
    return out


def write(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val",type=Path,required=True)
    parser.add_argument("--test",type=Path,nargs=2,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        validation=study(load_clips([args.val],split="val"),"validation",THRESHOLDS,Path(directory))
        decisions=[]
        for threshold in THRESHOLDS:
            trial=[r for r in validation if r["method"]=="blind_sync" and r["mean_vote_threshold"]==threshold
                   and r["strength"]==.28 and r["repetition_budget"]=="up_to_8s"]
            decisions.append({"threshold":threshold,
                              "nonclean_complete":sum(r["complete"] or 0 for r in trial if r["attack"]!="clean"),
                              "false_accept":sum(r["false_accept"] or 0 for r in trial)})
        best=max(decisions,key=lambda r:(-r["false_accept"],r["nonclean_complete"],r["threshold"]))
        record={"selection":best,"validation":decisions,"coarse_stride_samples":24,"refinement_peaks":4,
                "random_crop_samples":[240,7200],"runtime_scope":"research decoder only"}
        (args.out/"sync_selection.json").write_text(json.dumps(record,indent=2)+"\n")
        heldout=study(load_clips(args.test,split="test",per_speaker=1),"heldout",
                      (best["threshold"],),Path(directory))
    write(args.out/"sync_trials.csv",validation+heldout)
    write(args.out/"sync_summary.csv",summarize(validation+heldout))

if __name__=="__main__":
    main()
