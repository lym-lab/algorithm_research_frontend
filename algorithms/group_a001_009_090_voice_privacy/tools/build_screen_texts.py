"""为 a009 的 108 条候选生成筛选用的文本（texts.json），不跑任何模型。

用法（服务器）：
    /opt/e2e-venv/bin/python tools/build_screen_texts.py
输出：results/texts108.json  {"<idx>": "<transcript>"}
"""
import glob
import json
import os
import sys

ROOT = "/opt/e2e-repro"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

MANIFEST = "data/manifests/librispeech_spk4446_candidates108.jsonl"


def transcript_for(wav):
    chap = os.path.dirname(wav)
    base = os.path.splitext(os.path.basename(wav))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            p = line.strip().split(" ", 1)
            if len(p) == 2 and p[0] == base:
                return p[1]
    return ""


rows = [json.loads(l) for l in open(MANIFEST, encoding="utf-8")]
texts = {str(i): transcript_for(r["path"]) for i, r in enumerate(rows)}
missing = sum(1 for v in texts.values() if not v)
json.dump(texts, open("results/texts108.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"{len(texts)} texts, missing={missing} -> results/texts108.json")
