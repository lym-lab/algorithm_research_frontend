"""Validate Stage 7 trials and assemble the final evidence table from archived sources."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

from stage4.matched import KEYS, formal_run_identity
from experiments.summarize import describe

ROOT = Path.cwd()
WORK = ROOT / "stage7-work"
RUNS = WORK / "runs"
OUT = ROOT / "stage7-delivery"
STAGE4 = ROOT / "A046_DiscreteWM_stage4"
STAGE3 = ROOT / "A046_DiscreteWM_stage3"
SUPPLIER = WORK/"inputs/results/model"
CONDS = ("clean","gaussian","scale90","mp3_64")
DUR = "1"
KEY = lambda r: tuple(r[k] for k in KEYS)
REF = STAGE4/"docs/stage4/results/matched_trials.csv"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def payload_rate(rows):
    pattern = [r for r in rows if r["raw_bits"]]
    error = sum(a!=b for r in pattern for a,b in zip(r["raw_bits"],r["expected_bits"],strict=True))
    bits = sum(len(r["expected_bits"]) for r in pattern)
    return error,bits


def fold(rows, category, method, origin, protocol, condition, width, length, subset="all", notes=""):
    stats = describe(rows,bootstrap=False)
    errors, raw_total = payload_rate(rows)
    snr = [float(r["snr_db"]) for r in rows if r.get("snr_db")]
    return dict(category=category,method=method,evidence=origin,protocol=protocol,subset=subset,
                payload_bits=width,duration_s=length,condition=condition,planned_requests=len(rows),
                executed_rows=len(rows),embedded=stats["embedded_count"],complete=stats["complete_count"],
                complete_rate=stats["complete_recovery_rate_all"],raw_wrong_bits=errors if raw_total else None,
                raw_compared_bits=raw_total,ber=errors/raw_total if raw_total else None,
                ber_coverage=stats["candidate_ber_coverage"],defined_bit_coverage=stats["defined_bit_coverage_all"],
                conservative_loss=stats["conservative_loss_all"],snr_db=stats["snr_db"],
                snr_n=stats["snr_measured"],snr_min=min(snr) if snr else None,pesq_wb=stats["pesq_wb"],
                pesq_n=stats["pesq_measured"],pesq_coverage=stats["pesq_measured"]/len(rows) if condition=="clean" else None,
                embed_ms_p50=stats["embed_ms_p50"],extract_ms_p50=stats["extract_ms_p50"],
                embed_ms_p95=stats["embed_ms_p95"],extract_ms_p95=stats["extract_ms_p95"],
                failures=dict(Counter(r["status"] for r in rows if r["status"]!="ok")),notes=notes)


assert hashlib.sha256(REF.read_bytes()).hexdigest()=="5d5141b71f8590bc2db224cfe19e522cd552189f712b40b788b638b22386da9d"
references = read(REF)
historical = {b:[r for r in references if r["backend"]==b and r["condition"] in CONDS]
              for b in ("baseline","wavmark")}
expected = {KEY(r) for r in historical["baseline"]}
assert len(expected)==len(historical["baseline"])==len(historical["wavmark"])==144
assert expected=={KEY(r) for r in historical["wavmark"]}
modes = {}
worker_audits = {}
receipts = {}
template = None
independent = []
for mode in ("fixed","localized"):
    result = []
    for phase,n in (("clean32",36),("robust32",108),("clean8",36)):
        label=f"{phase}-{mode}"
        p = RUNS/f"{label}.csv"
        rows=read(p)
        assert len(rows)==n
        receipt = formal_run_identity(p,mode,n)
        identity={k:v for k,v in receipt.items() if k!="config"}
        template=identity if template is None else template
        assert identity==template
        assert receipt["checkpoint_metadata"]["step"]==5000
        receipts[label] = json.loads(p.with_suffix(".run.json").read_bytes())
        events=[json.loads(line) for line in (RUNS/f"{label}.worker.jsonl").read_text().splitlines()]
        start, stop=events[0],events[-1]
        assert start["event"]=="start" and start["embedder_pid"]!=start["extractor_pid"] and start["mode"]==mode
        calls=[e for e in events if e["event"]=="extract"]
        attempted=[r for r in rows if r["attack_applied"]=="1"]
        assert len(calls)==len(attempted)==stop["requests"] and stop["exit_code"]==0
        call_ids={}
        for seq,(call,row) in enumerate(zip(calls,attempted,strict=True),1):
            assert (call["sequence"],call["bits"],call["seed"])==(seq,int(row["bits"]),int(row["selection_seed"]))
            if call["error"] is None:
                assert len(call["wav_sha256"])==64 and row["decoded_bits"]
            call_ids[(row["sample"],row["trial"],row["condition"])]=call
        for row in rows:
            assert row["position_mode"]==mode and row["checkpoint_role"]=="formal" and not row["false_accept"]
            ex=call_ids.get((row["sample"],row["trial"],row["condition"]),{})
            enriched={**row,"extractor_pid":start["extractor_pid"] if ex else None,
                      "extractor_sequence":ex.get("sequence"),"extractor_wav_sha256":ex.get("wav_sha256"),
                      "raw_bit_errors":sum(a!=b for a,b in zip(row["expected_bits"],row["raw_bits"],strict=True)) if row["raw_bits"] else None}
            independent.append(enriched)
            result.append(enriched)
        worker_audits[label]=dict(embedder_pid=start["embedder_pid"],extractor_pid=start["extractor_pid"],request_count=len(calls),
                                  worker_errors=sum(bool(x["error"]) for x in calls),worker_exit_code=stop["exit_code"])
    thirty_two=[r for r in result if r["bits"]=="32"]
    assert len(thirty_two)==144 and {KEY(r) for r in thirty_two}==expected
    modes[mode]=result
assert {KEY(r) for r in modes["fixed"] if r["bits"]=="8"}=={KEY(r) for r in modes["localized"] if r["bits"]=="8"}
same_wav={KEY(r):r["extractor_wav_sha256"] for r in modes["fixed"] if r["extractor_wav_sha256"]}
other={KEY(r):r["extractor_wav_sha256"] for r in modes["localized"] if r["extractor_wav_sha256"]}
same_wav_count=sum(same_wav[k]==other[k] for k in same_wav.keys() & other.keys())
write(OUT/"STAGE7_INDEPENDENT_TRIALS.csv",independent)

final=[]
for model, vals in list(modes.items())+list(historical.items()):
    is_a=model in modes
    label={"fixed":"DiscreteWM Lite A fixed","localized":"DiscreteWM Lite A localized",
           "baseline":"DCT-QIM B","wavmark":"WavMark official low-level"}[model]
    category="A_paper_approximation" if is_a else ("CPU_traditional_baseline" if model=="baseline" else "external_comparator")
    evidence="stage7_independent" if is_a else "stage4_archived_trials"
    source="附带独立进程记录；候选 BER 仅计有候选行" if is_a else "历史预测结果；时延跨环境及口径，另读"
    for subset in ("all","test-clean","test-other"):
        part=[r for r in vals if (subset=="all" or r["official_subset"]==subset) and r["bits"]=="32"]
        for cond in (*CONDS,"all_four"):
            group=part if cond=="all_four" else [r for r in part if r["condition"]==cond]
            final.append(fold(group,category,label,evidence,"matched_12speakers_1s_32b",cond,32,DUR,subset,source))
    if is_a:
        part=[r for r in vals if r["bits"]=="8"]
        for subset in ("all","test-clean","test-other"):
            group=[r for r in part if subset=="all" or r["official_subset"]==subset]
            final.append(fold(group,category,label,evidence,"supplement_12speakers_1s_8b","clean",8,DUR,subset,source))
    else:
        full=[r for r in references if r["backend"]==model and r["condition"]!="unmarked"]
        assert len(full)==324
        final.append(fold(full,category,label,evidence,"stage4_matched_1s_32b_9_conditions","all_nine",32,DUR,notes="历史九条件共 324 个带标记请求，区别于 Stage 7 四条件"))

# Publication values are Table 1 percentages converted to fractions. Unpublished denominators stay blank.
for method, snr, pesq, values in (
    ("DiscreteWM paper",38.08,4.45,(0.12,0.73,0.12,0.13,0.28)),
    ("WavMark as reported in DiscreteWM paper",38.61,4.31,(0.43,5.72,0.61,0.56,2.58)),
):
    for cond, percent in zip((*CONDS,"paper_mean_eight"),values,strict=True):
        final.append(dict(category="paper_reported",method=method,evidence="Ji et al. arXiv:2412.13917v1 Table 1",
                          protocol="paper_larger_corpus_1s_32bps",subset="paper_combined",payload_bits=32,duration_s="1",
                          condition=cond,ber=percent/100,snr_db=snr if cond=="clean" else None,pesq_wb=pesq if cond=="clean" else None,
                          notes="论文报告值；语料、运行环境与本组不同；全条件均值按论文八类攻击/干净口径"))

for stage, split in ((1,"val"),(2,"val"),(2,"test")):
    path=SUPPLIER/f"libritts_60min_stage{stage}"/f"{split}_summary.json"
    data=json.loads(path.read_bytes())
    final.append(dict(category="A_paper_approximation",method=f"DiscreteWM Lite A Stage {stage}",evidence="member_A_handoff",
                      protocol="supplier_fixed_8b_seed42_full_clip",subset="held_out_speaker_2518" if split=="test" else "dev-clean",
                      payload_bits=8,duration_s="variable",condition="clean",planned_requests=data["sample_count"],
                      executed_rows=data["sample_count"],complete=data["watermarked_exact_sample_count"],
                      complete_rate=data["watermarked_exact_sample_count"]/data["sample_count"],
                      raw_wrong_bits=data["bit_count"]-data["watermarked_correct_bits"],raw_compared_bits=data["bit_count"],
                      ber=data["watermarked_ber"],ber_coverage=1,snr_db=data["mean_snr_db"],snr_n=data["sample_count"],
                      pesq_n=0,notes=f"供方 checkpoint step={data['checkpoint_step']}；与本组一秒随机负载分列"))

extended=read(STAGE3/"docs/stage3/results/capacity_extended.csv")
for width in (16,24,40,64):
    for sec in ("1","full"):
        rows=[r for r in extended if r["condition"]=="clean" and r["length_request_s"]==sec and int(r["bits"])==width]
        assert len(rows)==100
        final.append(fold(rows,"independent_extension","DCT-QIM B extended widths","stage3_archived_trials",
                          "stage3_capacity_extended","clean",width,sec,notes="传统离线扩展。20 幅源语音，在每组 100 个计划请求下统计"))
tiny=read(STAGE4/"docs/stage4/research/wav_validation.csv")
for cond in ("clean","gaussian20"):
    group=[r for r in tiny if r["split"]=="test" and r["method"]=="nearest" and r["condition"]==cond]
    assert len(group)==60
    complete=sum(r["complete"]=="1" for r in group)
    snr=[float(r["snr_db"]) for r in group if r["snr_db"] and cond=="clean"]
    pesq=[float(r["pesq"]) for r in group if r["pesq"] and cond=="clean"]
    final.append(dict(category="independent_extension",method="TinySpectralVQ B nearest fixed",evidence="stage4_archived_trials",
                      protocol="stage4_learned_carrier_0p64s",subset="test",payload_bits=8,duration_s="0.64",condition=cond,
                      planned_requests=60,executed_rows=60,complete=complete,complete_rate=complete/60,
                      ber=fmean(float(r["ber"]) for r in group),ber_coverage=1,snr_db=fmean(snr) if snr else None,
                      snr_n=len(snr),pesq_wb=fmean(pesq) if pesq else None,pesq_n=len(pesq),notes="B 的谱残差载波原理研究"))
sync=read(STAGE4/"docs/stage4/results/sync_trials.csv")
for decoder in ("fixed","packet_only","blind_sync"):
    group=[r for r in sync if r["study_split"]=="heldout" and r["method"]==decoder and r["attack"]!="clean" and r["complete"]!=""]
    assert len(group)==280
    complete=sum(r["complete"]=="1" for r in group)
    final.append(dict(category="independent_extension",method=f"DCT-QIM B sync {decoder}",evidence="stage4_archived_trials",
                      protocol="stage4_sync_main_heldout",subset="test",payload_bits="8/32",duration_s="variable",
                      condition="crop_pad",planned_requests=280,executed_rows=280,complete=complete,complete_rate=complete/280,
                      notes="裁剪/补零专用协议，计划请求含嵌入失败"))
for r in read(STAGE4/"docs/stage4/results/sync_dense_summary.csv"):
    final.append(dict(category="independent_extension",method=f"DCT-QIM B sync {r['decoder']}",evidence="stage4_archived_summary",
                      protocol="stage4_random_crop_extra",subset="test",payload_bits="8/32",duration_s="variable",
                      condition="random_crop",planned_requests=int(r["planned"]),executed_rows=int(r["planned"]),complete=int(r["complete"]),
                      complete_rate=int(r["complete"])/int(r["planned"]),extract_ms_p50=float(r["median_search_ms"]),
                      notes=f"无标记控制观察到 {r['false_accepts']}/{r['controls']} 次误接收；另立研究组"))
write(OUT/"STAGE7_FINAL_RESULTS.csv",final)
stat = {"formal_input_audit":json.loads((WORK/"input_audit.json").read_bytes()),"run_receipts":receipts,
        "worker_audits":worker_audits,"paired_historical_each":len(expected),
        "decoded_wav_same_across_modes":same_wav_count,"cross_mode_wavs_comparable":len(same_wav.keys() & other.keys()),
        "rows":len(independent),"run_statuses":dict(Counter(r["status"] for r in independent))}
(WORK/"evaluation_audit.json").write_text(json.dumps(stat,ensure_ascii=False,indent=2)+"\n")
for r in final:
    if r.get("subset")=="all" and r["protocol"] in ("matched_12speakers_1s_32b","supplement_12speakers_1s_8b"):
        print(r["method"],r["condition"],r["complete"],r["planned_requests"],r["ber"],r["ber_coverage"],r["snr_db"],r["pesq_wb"],r["embed_ms_p50"],r["extract_ms_p50"])
print(stat["rows"],stat["run_statuses"],"paired identical WAV",same_wav_count)
