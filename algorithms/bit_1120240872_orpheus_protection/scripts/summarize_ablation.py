"""消融结果汇总:三要素贡献表。用法:python scripts/summarize_ablation.py"""
import collections
import json
import statistics as st
from pathlib import Path

rows = [json.loads(l) for l in open(Path(__file__).parents[1] / "experiments/main/results.ndjson")
        if "abl_" in l]
table = collections.defaultdict(list)
for r in rows:
    drop = r["SIS_cloneRaw_vs_target"] - r["SIS_cloneAdv_vs_target"]
    table[r["tag"].rsplit("_c", 1)[0]].append((drop, r["SNR_dB"]))

desc = {"abl_full": "r12完整配方", "abl_noeot": "去EOT", "abl_novs": "去人声抑制",
        "abl_nocont": "去污染项", "abl_noidv": "L_ID回混音", "abl_ens2": "去Whisper编码器"}
order = ["abl_full", "abl_noeot", "abl_novs", "abl_nocont", "abl_noidv", "abl_ens2"]
print(f"{'配置':<12}{'drop_mean':>10}{'SNR':>8}  n  说明")
for k in order:
    if k in table:
        drops = [t[0] for t in table[k]]
        snrs = [t[1] for t in table[k]]
        print(f"{k:<12}{st.mean(drops):>+10.4f}{st.mean(snrs):>8.1f}  {len(drops)}  {desc.get(k, '')}")
